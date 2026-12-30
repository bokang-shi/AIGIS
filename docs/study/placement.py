"""From 112 selected identities to an ordered independent ranking."""

import math

from agreement import agreement, calculation
from production import learned, ordering, packet, requisites, resolve
from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    B,
    R,
    arrow,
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


def features():
    return page(
        5,
        'What the ranker sees for one protein',
        'A placement model scores each offered protein relative to the evidence available for the same molecule. Each row has 213 inputs in the full-kernel arm.',
        'P20 · native/error_panel20.py · surface   /   tail_score20.py · References   /   error_scalar20.py · design',
        table(
            [21, 12, 67],
            ['Block', 'Width', 'Calculation'],
            [
                ('Raw margins', 14, 'Eight carrier and six conditional scores, aligned by target.'),
                (
                    'Score views',
                    45,
                    'For each of nine channels take the log score, log rank, exponentiated score, reciprocal rank and gap to the best.',
                ),
                ('Competition', 18, 'Separate gaps to the strongest rival and to rank ten for each channel.'),
                (
                    'Cross-view',
                    11,
                    'Nine contrasts between models plus two counts of how many of the first six channels place this protein in the first four or first twelve.',
                ),
                (
                    'Query spread',
                    36,
                    'Per channel, compare first with second, fifth and thirteenth. Add log total mass minus the peak log score.',
                ),
                (
                    'Mass pressure',
                    9,
                    'For each normalised share p use -log(1 - p), with a numerical floor inside the log.',
                ),
                (
                    'Rarity',
                    45,
                    'For each channel use a tail statistic, tie count, two fixed tail levels and a rarity-adjusted score.',
                ),
                ('Training moments', 10, 'The mean and second moment of each of the five chemical outcomes.'),
                (
                    'Kernel forecasts',
                    25,
                    'Each of five estimates, its centred and standardised forms and the log ranks of raw and standardised values.',
                ),
                (
                    'Total',
                    213,
                    'One vector per offer. In the assigned arm the matrix is 112 × 213 per issued molecule.',
                ),
            ],
            nums=(1,),
            strong=(9,),
            font=11.3,
            pad=4.85,
        ),
        note(
            'Why include features shared by all 112 offers?',
            'A large gap between the best two scores tells a tree that one candidate is unusually clear. A flat distribution can favour different branches. These query-level features can interact with protein-specific inputs even though their value is repeated.',
        ),
        label='Stage 4   /   Feature accounting',
    )


def rarity_bars(c, w, h):
    x0 = 32
    d = 304
    vals = [6, 13, 27, 50, 79, 103, 137, 161, 142, 109, 70, 35, 26, 8, 11, 4, 4, 6, 9]
    assert sum(vals[-6:]) == 42
    # Grouped for display. The table below uses exact counts from the illustration.
    for i, v in enumerate(vals):
        height = 99 * v / 161
        x = x0 + i * d / len(vals)
        rect(c, x, 116 - height, 13, height, JADE if i >= 13 else CELADON)
    line(c, x0, 116, x0 + d, 116, GREY)
    line(c, x0 + 13 * d / len(vals) - 2, 7, x0 + 13 * d / len(vals) - 2, 116, FOREST, 1.3, (4, 2))
    text(c, x0, 13, 'Reference counts', B, 10.9, FOREST)
    text(c, x0, 132, 'Lower scores', R, 10.7, GREY)
    text(c, x0 + d, 132, 'Higher scores', R, 10.7, GREY, 'right')
    text(c, 364, 29, 'At least this high', B, 12.5, FOREST)
    text(c, 364, 62, '42 / 1,000', B, 26, JADE)
    text(c, 364, 84, '8 tie the query bin', R, 11.7, GREY)
    text(c, 364, 103, '34 are strictly higher', R, 11.7, GREY)


def rarity():
    return page(
        5,
        'Is a strong score unusual for this target?',
        'A target can score highly for almost every molecule. A reference histogram asks how unusual today’s evidence is for that specific protein and channel.',
        'P20 · native/tail_score20.py · bins, histogram, References.project   /   native/chemical_live20.py',
        figure(
            136,
            rarity_bars,
            'Illustrative histogram, grouped for display. Each real histogram has 160 bins. References come from allowed training rows and stay fixed during inference.',
        ),
        mathbox(
            'b = clip(floor[8 × (v + 20)], 0, 159)',
            'R = ln[(n + 1) / (0.5 + c − 0.5t)]',
            title='For log score v, reference size n and bin b',
            caption='c counts entries at or above b. t counts entries in the same bin. Subtracting half the tie count places the observation near the middle of its tie block.',
        ),
        sub(
            'Numerical example',
            'For v = -4.75, the bin index is 122. Let n = 1,000, c = 42 and t = 8. Then 34 are strictly higher. Half the eight ties contribute four more. The smoothed denominator becomes 38.5.',
        ),
        mathbox(
            'R = ln(1,001 / 38.5) = ln(26) = 3.2581',
            'tie feature = ln(1 + 8) = 2.1972',
            'adjusted score = R + v = 3.2581 − 4.75 = −1.4919',
            caption='Two further features use fixed tail cutoffs at bins 105 and 120. Five features per channel give 45 in total.',
        ),
        note(
            'Where leakage could enter',
            'The reference table must exclude a receiving development row and its linked study component when estimating a held result. Re-estimating it from a newly submitted library would also make Independent Prediction depend on unrelated queries.',
        ),
        label='Stage 4   /   Worked rarity calibration',
    )


def example_tree(c, w, h):
    def node(x, y, d, t, shade=FOG):
        rect(c, x, y, d, 35, shade)
        text(c, x + d / 2, y + 21.2, t, B, 11.6, FOREST, 'center', d - 9)

    node(158, 0, 187, 'Agreement count at least 2?', CELADON)
    for x, y, ans, offset in [(113, 74, 'Yes', -12), (390, 74, 'No', 13)]:
        arrow(c, w / 2, 36, x, y - 2)
        text(c, (x + w / 2) / 2 + offset, y - 27, ans, B, 10.5, FOREST, 'center')
    node(17, 74, 192, 'Rarity above 2.5?')
    node(321, 74, 140, 'Leaf     -0.24')
    for x, t, ans in [(52, '+0.31', 'Yes'), (175, '-0.13', 'No')]:
        arrow(c, 113, 110, x, 145)
        text(c, x + 10 if x < 100 else x - 10, 127, ans, B, 10.5, FOREST, 'center')
        node(x - 48, 146, 96, 'Leaf     ' + t, CELADON if x < 100 else FOG)
    text(c, 274, 139, 'T12 follows Yes then Yes.', B, 12, JADE)
    text(c, 274, 159, 'T10 follows Yes then No.', B, 12, GREY)
    text(c, 274, 177, 'The fitted splits differ by tree and role.', R, 11, GREY)


def trees():
    return page(
        5,
        'How a tree changes admission',
        'LightGBM builds a sequence of decision trees. An offer follows feature tests to a terminal value, called a leaf. Add the contributions to obtain a raw margin.',
        'P20 · native/chemical_train20.py · one   /   native/chemical_live20.py · Calibrator.block',
        figure(
            183,
            example_tree,
            'Illustrative second tree. Use top-four agreement counts of 3 and 2, with rarity values 3.26 and 1.80 for T12 and T10 respectively. The agreement feature counts top-four placements across six views.',
        ),
        table(
            [34, 22, 22, 22],
            ['Contribution', 'T12', 'T10', 'T12 lead'],
            [
                ('Starting margin', '-2.40', '-2.40', '0.00'),
                ('Tree 1', '+0.65', '+0.65', '0.00'),
                ('Tree 2', '+0.31', '-0.13', '+0.44'),
                ('Tree 3', '+0.15', '+0.52', '+0.07'),
                ('Final margin', '-1.29', '-1.36', '+0.07'),
            ],
            nums=(1, 2, 3),
            strong=(4,),
            caption='A toy model with three already scaled leaf contributions. If nine rivals score higher, T12 takes rank ten and T10 falls to eleven.',
        ),
        sub(
            'What the deployed learner does',
            'Each placement fit uses 170 boosting rounds, learning rate 0.055, up to 17 leaves, maximum depth 6, a minimum of 160 training examples per leaf and L2 penalty 3.7. A new request averages the raw margins from four fitted roles.',
        ),
        note(
            'Admission and ordering can use one score',
            'The highest ten values decide membership. Their order also gives the initial ranking. The two duties remain conceptually distinct even though this model performs them together.',
        ),
        label='Stage 4   /   Illustrative learned decision',
    )


IND_ROWS = [
    ('T01', 2.00),
    ('T03', 1.30),
    ('T02', 1.00),
    ('T05', 0.35),
    ('T04', 0.10),
    ('T06', -0.35),
    ('T08', -0.60),
    ('T07', -0.92),
    ('T09', -1.07),
    ('T12', -1.29),
    ('T10', -1.36),
    ('T11', -1.46),
]
SIG = [1 / (1 + math.exp(-v)) for _, v in IND_ROWS]
DEN = sum(SIG) + 0.68


def independent():
    rows = [(i + 1, t, f'{v:.2f}', f'{p:.5f}', f'{p / DEN:.5f}') for i, ((t, v), p) in enumerate(zip(IND_ROWS, SIG))]
    return page(
        5,
        'Read a calibrated Independent order',
        'Continue the T12 example without a learned prior. These fictitious identifiers and margins show the calibrated ten and the two nearest misses.',
        'P20 · native/error_live20.py · select   /   joint/residual_relay20.py · payload   /   candidate.py',
        mathbox(
            'uᵢ = sigmoid(zᵢ)                   pᵢ = uᵢ / Σⱼ uⱼ',
            f'Σⱼ uⱼ = {sum(SIG):.6f} for the twelve below + 0.680000 for the remaining 100',
            f'         = {DEN:.6f} over all 112 offers',
            title='Normalise the assigned margins for a molecular distribution',
        ),
        table(
            [13, 23, 19, 21, 24],
            ['Rank', 'Protein', 'Margin z', 'Sigmoid u', 'Share p'],
            rows,
            nums=(0, 2, 3, 4),
            strong=(0, 9),
            font=11.4,
            pad=4.55,
            caption='Ranks 1 to 10 form the calibrated ten. The other 100 offers are assumed to score below T11. Protein IDs outside the 112 receive zero molecular mass in this arm.',
        ),
        sub(
            'Check two numbers by hand',
            'For T01 the sigmoid is 1 / (1 + exp(-2)) = 0.88080. Dividing by 6.105935 gives 0.14425. T12 edges T10 by 0.07 on the margin scale and about 0.00190 on the normalised scale.',
        ),
        note(
            'Where the ten can still change',
            'A verified learned order takes precedence where eligible. Joint Prediction can also use library evidence. Selective revisits the tail. Optional response leaves the chosen order intact.',
        ),
        label='Stage 4   /   Fully worked order',
    )


def projected():
    return page(
        5,
        'The compressed alternative',
        'A second molecular calibration looks for information that survives compression into 1,280 coordinates. It can make different errors from the full kernel.',
        'P20 · native/error_scalar20.py · project, responses, ridge   /   native/error_live20.py · Calibrator',
        sub(
            'From bits to signed sums',
            'Within each view, permute 2,048 bit positions reproducibly using seed 618931 and multiply by fixed signs. Reshape into eight rows of 256 and sum down each column. Divide by the square root of five times the number of set bits, with a minimum count of one.',
        ),
        mathbox(
            'Example column     [1, 0, −1, 1, 0, 0, 0, 0]  →  sum = 1',
            '20 set bits in this view  →  1 / √(5 × 20) = 0.10',
            '5 × 256 projected values + one intercept = 1,281',
            title='Illustrative projection',
        ),
        sub(
            'Its outputs also differ',
            'The model fits centred linear ridge regression with penalty 1.75. Four role fits contribute to the fresh-query path. The first two targets are active and reported shares. Three residuals compare training labels with earlier forecasts.',
        ),
        table(
            [27, 73],
            ['Residual', 'What is removed'],
            [
                ('Active-share error', 'Subtract the normalised protein forecast on rows with a measured active.'),
                ('Report-share error', 'Subtract the report-list softmax on rows with a report.'),
                (
                    'Measured-sign error',
                    'Subtract the assigned sign sigmoid on measured pairs. Unknown pairs contribute zero.',
                ),
            ],
        ),
        sub(
            'Where the routes meet',
            'Both models share the ordered 96-protein core. Each independently finds up to 16 additional proteins using its own predictions, then ranks 112 offers. Their fitted support, response definitions and representation differ. A performance gap between them cannot be assigned solely to the kernel shape.',
        ),
        note(
            'Control arms',
            'The internal `rate`, `count` and `rotated` models answer diagnostic questions. The release uses the `assigned` offers for its molecular ranking and for the optional average.',
        ),
        label='Stage 4   /   Optional model',
    )


def mean():
    return page(
        5,
        'Average by target identity',
        'When an operator enables the two-model average, each molecular model distributes one unit of evidence over its own 112 offers. Their extra proteins can differ.',
        'P20 · joint/combined_calibrations20.py · distribution, combine   /   joint/residual_relay20.py · payload',
        flow(
            [
                ('112 + 112', 'two offer lists'),
                ('2,117', 'align IDs'),
                ('50 / 50', 'average mass'),
                ('10', 'take the leaders'),
            ]
        ),
        mathbox(
            'p(t) = 0.5 pᴷ(t) + 0.5 pᴾ(t)',
            title='K denotes the kernel model and P the projected model',
            caption='Map each offer’s protein ID to the common axis. A missing offer contributes zero from that model. Never average two rows simply because the columns have the same position.',
        ),
        table(
            [21, 21, 21, 18, 19],
            ['Protein', 'Kernel', 'Projected', 'Mean', 'Order'],
            [
                ('A', '0.37', '0.18', '0.275', '2'),
                ('B', '0.24', '0.42', '0.330', '1'),
                ('C', '0.19', '0.12', '0.155', '3'),
                ('D', '0.20', '0', '0.100', '5'),
                ('E', '0', '0.28', '0.140', '4'),
                ('Total', '1.00', '1.00', '1.000', ''),
            ],
            nums=(1, 2, 3, 4),
            strong=(1,),
            caption='Reduced example with three common offers and one extra on each side. The real union contains at least 112 and at most 128 unique proteins before Joint messages.',
        ),
        sub(
            'Why choose the simpler default?',
            'In the pooled development comparison, Joint MAP@10 was 0.709592 with the full kernel and 0.710494 with the equal average. The average recovered 224 more active records and 29 fewer weak records in ten. It also lost seven active leaders. The extra model requires its own checked assets and computation.',
        ),
        note(
            'What is averaged',
            'The worker averages normalised molecular evidence before Joint propagation. The Selective policy can still consult the original full-kernel margins. Neither operation takes an arithmetic mean of the final ranks.',
        ),
        label='Stage 4   /   Optional ensemble',
    )


def choices():
    return page(
        5,
        'Find where a correct target was lost',
        'Trace a single active protein through eligibility, nomination, admission and order. A missing target can have several different explanations.',
        'P20 · native/KERNEL_RESULTS.md, error_scalar20.py   /   candidate.py   /   joint/residual_relay20.py',
        table(
            [26, 30, 44],
            ['Question', 'Observable failure', 'What could fix that failure?'],
            [
                (
                    'Was it eligible?',
                    'The target lies outside the selected protein axis.',
                    'Examine catalogue choice and identifier mapping. No ordering rule can restore an ineligible protein.',
                ),
                (
                    'Was it proposed?',
                    'It is absent from the core, expansion, relevant peers and learned order.',
                    'Improve discovery or use an additional source such as a supported peer.',
                ),
                (
                    'Was it admitted?',
                    'It falls outside the resolved Balanced ten.',
                    'Check the admission basis, support and competition at rank ten.',
                ),
                (
                    'Was it early?',
                    'The target occupies rank nine with several unknowns above it.',
                    'Improve ordering among returned proteins. This can increase MAP while preserving recall.',
                ),
                (
                    'Did context move it?',
                    'It enters or leaves after Joint propagation.',
                    'Reconstruct the supplied library, eligible contacts and total borrowed mass.',
                ),
                (
                    'Did Selective move it?',
                    'The pre-filter ten and final ten differ.',
                    'Look at the historical neighbours and the protected prefix before interpreting the loss.',
                ),
            ],
        ),
        sub(
            'A small ceiling calculation',
            'Suppose a molecule has four known actives, three are eligible, two enter the molecular offers and one reaches the ten at rank four. With that offer set, the best possible recall is 2/4. The observed recall is 1/4. Moving the returned active to rank one would improve early precision while leaving recall at 1/4.',
        ),
        note(
            'Check which denominator the benchmark actually uses',
            'Some benchmarks define relevance only on a common eligible set. In that case the example’s denominator would be three. Preserve the stated evaluation universe and report unsupported targets separately.',
        ),
        label='Stage 4   /   Diagnostic reasoning',
    )


def sheets():
    return [features(), rarity(), trees(), agreement(), calculation(), independent(), learned(), packet(), ordering(), resolve(), requisites(), choices()]
