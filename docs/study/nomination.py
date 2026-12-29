"""The established initial slate, chemical model and deduplicated additions."""

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    SAGE,
    SILVER,
    B,
    R,
    arrow,
    columns,
    figure,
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


def mass():
    return page(
        4,
        'Turn margins into comparable scores',
        'Nine transformations of the 14 margins supply different views of the same 2,117 proteins. Six views determine the first set of offers.',
        'P20 · native/tail_score20.py · aligned, probabilities   /   joint/conditional_control20.py · direct',
        sub(
            'Two normalisations',
            'A sigmoid maps one real number onto the interval from zero to one. A softmax transforms an entire vector into positive shares summing to one. The scorer uses natural logarithms of its transformed scores to keep small numbers manageable.',
        ),
        mathbox(
            'sigmoid(z) = 1 / (1 + exp(−z))',
            'normalised sigmoid shareᵢ = sigmoid(zᵢ) / Σⱼ sigmoid(zⱼ)',
            'softmax shareᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)',
            caption='Illustration. For margins 0 and ln(3), the sigmoids are 0.50 and 0.75. Dividing by 1.25 gives shares 0.40 and 0.60. Softmax gives 0.25 and 0.75. The same order can carry different margins.',
        ),
        table(
            [16, 34, 50],
            ['Channel', 'Source', 'Value carried forward'],
            [
                (
                    '1 to 4',
                    'Protein, Direct, Consensus and Panel',
                    'Log of each target’s normalised sigmoid share within the corresponding model.',
                ),
                ('5 and 6', 'Assigned list and Reports list', 'Log softmax of active-list or report-list margins.'),
                ('7', 'Presence list', 'Log softmax of the unsigned-input active-list margins.'),
                (
                    '8',
                    'Report and measured-sign combination',
                    'Multiply report mass by the assigned sign sigmoid. Renormalise across proteins, then take logs.',
                ),
                ('9', 'Assigned sign', 'Log sigmoid only. There is no sum-to-one constraint for this field.'),
            ],
            font=11.4,
        ),
        note(
            'What a large value says',
            'A high report score may reflect which protein is commonly measured. A high conditional sign may reflect discrimination among measured pairs. Channel 8 rewards both. The code name `purity` for channel 9 carries no chemical-purity interpretation.',
        ),
        label='Stage 3   /   Score preparation',
    )


def anatomy(c, w, h):
    def row(y, tag, left, right, tone=FOG):
        text(c, 0, y + 17, tag, B, 11.7, FOREST)
        rect(c, 87, y, w - 87, 25, tone)
        text(c, 97, y + 16.9, left, B, 11.7, FOREST)
        text(c, w - 10, y + 16.9, right, R, 11.3, GREY, 'right')

    row(0, 'Full axis', '2,117 eligible targets', 'Nine score channels')
    arrow(c, 106, 25, 106, 42)
    row(43, 'Agreement', 'Top 12 in any of six views', 'At most 72 unique')
    arrow(c, 106, 68, 106, 85)
    row(86, 'Complete', 'Fill to 96 by reciprocal ranks', 'Shared core', CELADON)
    arrow(c, 106, 111, 106, 128)
    row(129, 'Expand', 'Add 16 different targets', 'Kernel evidence', CELADON)
    arrow(c, 106, 154, 106, 171)
    row(172, 'Place', '112 offers each receive a learned margin', 'Top 10 in one route')


def core():
    return page(
        4,
        'How 2,117 become 96',
        'Nomination determines which proteins have an opportunity to compete. A lock here protects entry into the proposal set only.',
        'P20 · native/tail_score20.py · prepared   /   native/error_scalar20.py · expansion',
        figure(197, anatomy),
        mathbox(
            'priority(t) = Σⱼ 1 / rankⱼ(t) + 9 × 1{best rank ≤ 12}',
            title='Use the first six score channels and one-based ranks',
            caption='The indicator is one if any of the six ranks is at most 12. No unlocked protein can earn a bonus. Six lists of 12 contribute at most 72 distinct proteins, leaving at least 24 positions for other candidates.',
        ),
        table(
            [16, 46, 18, 20],
            ['Target', 'Ranks in the six channels', 'Locked', 'Priority'],
            [
                ('P', '2, 18, 75, 99, 24, 43', 'Yes', '9.64391'),
                ('Q', '13, 14, 15, 16, 17, 18', 'No', '0.39190'),
                ('R', '61, 38, 50, 74, 9, 88', 'Yes', '9.19870'),
                ('S', '36, 54, 51, 52, 48, 60', 'No', '0.12263'),
            ],
            nums=(3,),
            caption='Illustration. P earns 9 + 1/2 + 1/18 + 1/75 + 1/99 + 1/24 + 1/43. R outranks Q at nomination because a single strong view protects it. The learned ranker can reverse that judgement.',
        ),
        note(
            'Stable tie handling',
            'Sort the full axis by decreasing priority and take 96. Stable sorting preserves the previous order on exact ties. The target-axis order must therefore agree with the installed model.',
        ),
        label='Stage 3   /   Candidate nomination',
    )


def kernelcurve(c, w, h):
    ox, oy, d, e = 37, 152, 221, 133
    for j in range(5):
        x = ox + d * j / 4
        y = oy - e * j / 4
        line(c, ox, y, ox + d, y, CELADON, 0.85)
        text(c, ox - 6, y + 3, f'{j / 4:.2f}', R, 9.8, GREY, 'right')
        text(c, x, oy + 15, f'{j / 4:.2f}', R, 9.8, GREY, 'center')
    line(c, ox, oy, ox + d, oy, GREY)
    line(c, ox, oy - e, ox, oy, GREY)
    for fun, col in [
        (lambda t: t, GREY),
        (lambda t: (t + t**3) / 2, JADE),
        (lambda t: 0.55 * t * t + 0.45 * t**5, FOREST),
    ]:
        for j in range(80):
            a, b = j / 80, (j + 1) / 80
            line(c, ox + d * a, oy - e * fun(a), ox + d * b, oy - e * fun(b), col, 1.65 if col != GREY else 0.75)
    text(c, ox, 10, 'Kernel value', B, 10.9, FOREST)
    text(c, ox + d / 2, oy + 31, 'Input similarity', B, 10.9, FOREST, 'center')
    for i, (a, b, col) in enumerate(
        [
            ('Unchanged', 'Similarity itself', GREY),
            ('Full kernel', '0.5 times the sum of t and t cubed', JADE),
            ('Local kernel', 'Weighted powers 2 and 5', FOREST),
        ]
    ):
        y = 37 + 46 * i
        line(c, 291, y - 4, 314, y - 4, col, 2)
        text(c, 324, y, a, B, 12.8, col)
        text(c, 324, y + 16, b, R, 11.1, GREY, limit=176)


def geometry():
    return page(
        4,
        'Why fit a second chemical kernel?',
        'The local ligand calculation asks how well historical records support a protein. The full kernel learns recurring target patterns across permitted development molecules.',
        'P20 · native/chemical_learn20.py · formula   /   native/chemical_measure20.py · fit',
        figure(
            187,
            kernelcurve,
            'Only the shape of each function is compared. The full kernel uses an equal mean of five similarities. The local kernel also gives the primary fingerprint an extra vote.',
        ),
        sub(
            'One similarity per query and support molecule',
            'A **support molecule** is a training structure retained to evaluate a kernel expansion. For every query-support pair, take the arithmetic mean of the five Tanimotos and evaluate the curved function. Quantise each result to a multiple of 1/65,535.',
        ),
        mathbox(
            't = 0.421754386',
            'u = (t + t³) / 2 = 0.248387345',
            'q = floor(65,535 × u + 0.5) = 16,278',
            'k = q / 65,535 = 0.248386358',
            title='The two structures from Chapter 2',
        ),
        note(
            'Why use both t and its cube?',
            'The linear term preserves moderate similarity. Cubing gives close pairs greater relative influence. For t = 0.5 the full kernel is 0.3125. For t = 0.9 it is 0.8145. The difference reflects a design choice tested on development data.',
        ),
        para(
            'The full kernel retains all five binary views. A compressed alternative uses signed projections and a different regression target. The comparison between them changes several ingredients at once.'
        ),
        label='Stage 3   /   Full molecular kernel',
    )


def outcomes():
    return page(
        4,
        'Five quantities for every target',
        'Each training record has three possible states for a particular protein. A reported active, a reported weak and an unknown have different consequences.',
        'P20 · native/chemical_measure20.py · response   /   native/KERNEL_RESULTS.md',
        sub(
            'Turn observations into regression targets',
            'Write A = 1 for active and W = 1 for weak. A reported pair has R = A + W = 1. Let a and r count the active and reported targets of this molecule. Let p be the protein’s smoothed active fraction over its measured training pairs.',
        ),
        mathbox(
            'p = (target active count + 0.5) / (target report count + 1)',
            'Y = [ A / max(1, a), R / max(1, r), A, W, A − R p ]',
            title='Five outputs per protein',
        ),
        table(
            [20, 14, 15, 11, 12, 16, 12],
            ['Target', 'Record', 'A share', 'R share', 'A', 'W', 'Sign'],
            [
                ('P', 'Active', '0.50', '0.25', '1', '0', '0.70'),
                ('Q', 'Active', '0.50', '0.25', '1', '0', '0.30'),
                ('R', 'Weak', '0', '0.25', '0', '1', '-0.40'),
                ('S', 'Weak', '0', '0.25', '0', '1', '-0.80'),
                ('T', 'Unknown', '0', '0', '0', '0', '0'),
            ],
            nums=(2, 3, 4, 5, 6),
            font=11.4,
            caption='Illustration with two active and four reported targets. Assume smoothed active fractions of 0.30, 0.70, 0.40 and 0.80 for P through S. The fifth column of Y is a signed residual.',
        ),
        columns(
            [
                sub('Why divide by a and r?', smallhead=True),
                para(
                    'A broadly measured compound would otherwise contribute many more units of positive credit than one with a narrow panel. Shares give each nonempty row a fixed budget.'
                ),
            ],
            [
                sub('Why retain the indicators?', smallhead=True),
                para(
                    'A recorded active for P can carry information even if this molecule has many other actives. Separate indicators preserve that local information alongside the shares.'
                ),
            ],
        ),
        note(
            'Zero is a coding decision',
            'Unknown pairs contribute zero to the raw indicators and the measured-sign residual. They are alternatives in a retrieval problem. They are never recoded as observed weak measurements.',
        ),
        label='Stage 3   /   Learning target',
    )


def fitting():
    return page(
        4,
        'Fit the kernel, then reuse its weights',
        'The large linear systems are solved during training. A new molecule needs its similarities to the stored supports and a weighted sum for each output.',
        'P20 · native/chemical_measure20.py · fit, evaluate, mean   /   native/KERNEL_RESULTS.md',
        mathbox(
            'Gᵢⱼ = kernel(xᵢ, xⱼ)            μ = mean of training Y',
            '(G + 0.25 I) α = Y − μ',
            'prediction(x) = μ + Σⱼ kernel(x, xⱼ) αⱼ',
            title='Centred kernel ridge regression',
            caption='One Gram matrix serves 2,117 × 5 = 10,585 output coordinates for the aligned model. The separately rotated controls reuse its factorisation.',
        ),
        sub(
            'A two-support example',
            'For one coordinate let the labels be 1 and 0, so their mean is 0.5. Suppose the support pair has mean Tanimoto 0.4. A query has mean Tanimotos 0.7 and 0.3 to the two supports. The quantised kernel values are 0.231998, 0.521508 and 0.163500.',
        ),
        mathbox(
            '1.25 α₁ + 0.231998 α₂ =  0.5',
            '0.231998 α₁ + 1.25 α₂ = −0.5',
            'α₂ = −α₁, so α₁ = 0.5 / (1.25 − 0.231998) = 0.491158',
            'prediction = 0.5 + (0.521508 − 0.163500) × 0.491158',
            '                   = 0.67584',
            title='Solve one coordinate',
        ),
        sub(
            'Scaling to the actual model',
            'Six support fits contain 9,160 to 9,163 molecules each. For each output and control arm, store signed 16-bit coefficients using a scale equal to the largest absolute coefficient divided by 32,767, with a fallback scale of one for all-zero vectors. Restore the scale after multiplying.',
        ),
        note(
            'What reaches the next stage',
            'For new cleared chemistry the worker averages the six predictions and their stored first and second moments. A regression estimate can fall outside the unit interval. The ranker consumes it as evidence.',
        ),
        label='Stage 3   /   Worked full-kernel regression',
    )


def extra():
    return page(
        4,
        'Give 16 outsiders a chance',
        'A protein can be missing from all six nomination lists yet have strong support in the learned chemistry. The worker adds a second path into competition.',
        'P20 · native/error_scalar20.py · rank, expansion, coordinates   /   native/chemical_live20.py · block',
        sub(
            'Compare a target with its own training scale',
            'The same raw estimate can be unusual for a rare protein and ordinary for a frequently recorded one. Use the first and second moments of each training output to standardise the kernel estimate v.',
        ),
        mathbox(
            'z = (v − μ) / √[max(0, m₂ − μ²) + 0.005²]',
            'v = 0.09, μ = 0.01, m₂ = 0.01   →   z = 0.08 / 0.09962 ≈ 0.803',
            caption='Illustration for a binary indicator. The small positive floor limits amplification at near-zero variance. The five raw outputs and their standardised values are ranked across all eligible targets.',
        ),
        mathbox(
            'priority = 1 / a + 0.40 / r + 0.75 / u + 0.30 / w',
            title='Four one-based ranks',
            caption='a and r are the ranks of predicted active and reported shares. u and w are the ranks of the standardised active and weak indicators. The first 96 proteins are excluded before taking the best 16.',
        ),
        table(
            [15, 12, 12, 12, 12, 18, 19],
            ['Target', 'a', 'r', 'u', 'w', 'Priority', 'Order'],
            [
                ('P', 6, 24, 8, 70, '0.28137', '3'),
                ('Q', 53, 9, 4, 5, '0.31081', '2'),
                ('R', 35, 30, 22, 1, '0.37600', '1'),
                ('S', 10, 32, 12, 92, '0.17826', '4'),
            ],
            nums=(1, 2, 3, 4, 5, 6),
            strong=(2,),
            caption='Illustration among four eligible outsiders. R earns 1/35 + 0.40/30 + 0.75/22 + 0.30/1. The same computation runs across all 2,021 outsiders.',
        ),
        note(
            'Why can weak evidence increase priority?',
            'A salient weak signal can identify a protein worth assessing. Entry gives the final learner a chance to compare it with competing evidence. The signal need not increase its final rank.',
        ),
        label='Stage 3   /   Additional nominations',
    )


def opportunity(c, w, h):
    x = 106
    d = 322
    for i, (s, v, delta) in enumerate(
        [
            ('Original offers', 0.9085793, 0),
            ('Expanded offers', 0.9251862, 0.0166069),
            ('Original ten', 0.7766069, 0),
            ('Expanded ten', 0.7833931, 0.0067862),
        ]
    ):
        y = 20 + 25 * i + (10 if i > 1 else 0)
        text(c, x - 10, y + 10.7, s, B, 11.4, FOREST, 'right')
        rect(c, x, y, d, 14, FOG)
        rect(c, x, y, d * (v - delta), 14, SAGE if i % 2 == 0 else JADE)
        if delta:
            rect(c, x + d * (v - delta), y, d * delta, 14, FOREST)
        text(c, w - 3, y + 11.1, f'{100 * v:.2f}%', B, 11.5, FOREST, 'right')
    text(c, x, 10, '0%', R, 9.9, GREY)
    text(c, x + d, 10, '100% of known active records', R, 9.9, GREY, 'right')
    line(c, x, 68, x + d, 68, SILVER)


def gains():
    return page(
        4,
        'Did extra nominations change the ten?',
        'A development comparison isolates the opportunity created by the extra positions. An active inside the offer set still has to beat enough rivals to be returned.',
        'P20 · native/KERNEL_RESULTS.md · Matched development comparison, What the extra positions rescued',
        figure(
            125,
            opportunity,
            'Later development set. Denominator 18,125 active records on 18,323 eligible queries. These are pooled record fractions. Chapter 11 distinguishes them from per-query recall.',
        ),
        table(
            [34, 19, 19, 28],
            ['Quantity', '96 offers', '112 offers', 'Change'],
            [
                ('Reachable active records', '16,468', '16,769', '+301'),
                ('Active at rank 1', '9,044', '9,108', '+64'),
                ('Active in ten', '14,076', '14,199', '+123'),
                ('Weak in ten', '6,673', '6,687', '+14'),
                ('MAP@10', '0.665887', '0.671951', '+0.006064'),
            ],
            nums=(1, 2, 3),
            strong=(4,),
            caption='Mean average precision at ten uses 14,631 queries with at least one measured active. The paired group interval for the MAP gain was +0.002674 to +0.009454.',
        ),
        sub(
            'Follow the replacements',
            'The expansion made an active reachable on 226 previously uncovered molecules. On 127 of these, an active reached the ten. Among 2,205 incoming entries, 133 were active, 29 weak and 2,043 unmeasured. The displaced entries included 10 active and 15 weak records. The net changes are therefore +123 and +14.',
        ),
        note(
            'What remains unresolved',
            'The count-only placement control also received the expanded offers. Full placement recovered 122 more actives and 127 fewer weak records, yet the MAP difference was +0.000664 with an interval from -0.002551 to +0.003879. That contrast tests only the additional ranking variables.',
        ),
        label='Stage 3   /   Development evidence',
    )


def sheets():
    return [mass(), core(), geometry(), outcomes(), fitting(), extra(), gains()]
