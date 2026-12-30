"""Scoring worked examples, matched data and limits on interpretation."""

from interpretation import change_prior, paired_transfer, panels, weighting, workload
from interpretation import preference as reversal
from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    SAGE,
    SILVER,
    STONE,
    WARM,
    WARN,
    WHITE,
    B,
    R,
    circ,
    columns,
    figure,
    flow,
    line,
    mathbox,
    note,
    page,
    paragraph,
    rect,
    sub,
    table,
    text,
)


def populations():
    return page(
        11,
        'Start with the evaluation population',
        'A score is interpretable only when the task, information available to the model, population, rank budget and denominator travel with it.',
        'P18 · verify.py, RESULTS.md   /   P20 · CLOSEOUT.md, joint/TANIMOTO_EVIDENCE.md',
        table(
            [30, 24, 46],
            ['Research question', 'Counting unit', 'What must remain fixed'],
            [
                (
                    'Which protein comes first?',
                    'Positive query',
                    'Catalogue, information cutoff and relevance definition.',
                ),
                (
                    'How many reported actives enter ten?',
                    'Measured pair',
                    'Eligible queries, target mask and budget of ten per issued query.',
                ),
                (
                    'Are actives above weak records?',
                    'Within-query pair, then query',
                    'Mixed-sign population and treatment of missing targets.',
                ),
                (
                    'Does one score discriminate associations?',
                    'Pair with defined label',
                    'Label construction, negatives and held records.',
                ),
                (
                    'Does a library help?',
                    'Paired query',
                    'Members allowed to vote, aliases, starting molecular fit and role boundaries.',
                ),
            ],
        ),
        sub('A working denominator ledger'),
        table(
            [35, 19, 22, 24],
            ['Raw development', 'Eligible', 'With active', 'With both signs'],
            [
                ('Earlier period', '3,518', '3,518', '361'),
                ('Later period', '18,323', '14,631', '6,119'),
                ('Combined', '21,841', '18,149', '6,480'),
            ],
            nums=(1, 2, 3),
            caption='The raw role-omitted study excludes fourteen earlier and one later identity alert. The historical fixed Original population contains 21,856 queries.',
        ),
        note(
            'A necessary distinction',
            'Standard MAP@10, Hit@1 and mean Recall@10 here average over positive queries. Active and weak counts use all eligible rows. An active-first count divided by all rows describes a different endpoint.',
        ),
        label='Study design   /   Units and denominators',
    )


def strip(c, w, h):
    outcomes = ['A', 'W', 'A', '?', '?', 'A', '?', 'W', '?', '?']
    for i, (xx, status) in enumerate(zip([5 + 50 * i for i in range(10)], outcomes)):
        text(c, xx + 20, 12, str(i + 1), B, 11.5, FOREST, 'center')
        fill = {'A': JADE, 'W': WARM, '?': FOG}[status]
        fg = {'A': WHITE, 'W': WARN, '?': STONE}[status]
        rect(c, xx, 20, 40, 36, fill, edge=SILVER if status == '?' else None)
        text(c, xx + 20, 44, status, B, 16.5, fg, 'center')
        if status == 'A':
            line(c, xx + 20, 58, xx + 20, 66, JADE, 1.1)
            text(c, xx + 20, 82, {0: '1/1', 2: '2/3', 5: '3/6'}[i], B, 12, FOREST, 'center')
    text(c, 0, 104, 'A = measured active', B, 11.4, JADE)
    text(c, 164, 104, 'W = measured weak', B, 11.4, WARN)
    text(c, 339, 104, '? = unmeasured', B, 11.4, GREY)


def ap():
    return page(
        11,
        'Work out AP@10 by hand',
        'Molecule M has four known active targets. The returned ten contain three of them at ranks 1, 3 and 6. The fourth falls outside the list.',
        'P18 · verify.py   /   P20 · joint/TANIMOTO_EVIDENCE.md   /   Illustrative query',
        figure(
            111,
            strip,
            'Only ranks where a known active appears contribute a precision term. Every earlier position occupies space in the precision denominator.',
        ),
        mathbox(
            'Precision at r = active returns through r / r',
            'AP@10 = Σᵣ₌₁…₁₀ 1[active at r] × Precision at r / A',
            '           = (1/1 + 2/3 + 3/6) / 4 = 0.5417',
            title='Average precision at ten   /   A counts all known active targets for M',
            caption='The missed fourth target supplies zero precision credit. Dividing by three would erase that miss and inflate the score to 0.7222.',
        ),
        columns(
            [
                sub(
                    'Hit@1',
                    'One if the first target is active, else zero. Here the result is **1**. It gives no extra credit for recovering the other two targets.',
                ),
            ],
            [
                sub(
                    'Recall@10',
                    'The fraction of all known actives that appear in the ten. Here 3 / 4 = **0.75**. Moving the three among the ten leaves recall unchanged.',
                ),
            ],
        ),
        sub(
            'What if there are fifteen known actives?',
            'The denominator stays fifteen. Even a perfect ordering of ten actives can earn at most 10/15 = 0.6667 here. The number of actives changes the attainable ceiling. Comparing mixtures of single-target and highly annotated molecules requires care.',
        ),
        note(
            'A useful shortcut',
            'With only one known active, AP@10 is 1 divided by its rank if returned, and zero otherwise. A change from rank 5 to rank 2 adds 0.30 for that molecule.',
        ),
        label='Worked metric   /   Top-ten retrieval',
    )


def meanap():
    return page(
        11,
        'From AP to MAP and recall',
        'MAP is the mean of the per-molecule average precisions. The molecule with many targets gets one vote in that mean, as does the molecule with one.',
        'P18 · verify.py   /   P20 · joint/TANIMOTO_EVIDENCE.md   /   Illustrative collection',
        table(
            [15, 18, 20, 17, 13, 17],
            ['Molecule', 'Actives', 'Hit ranks', 'AP@10', 'Hit@1', 'Recall'],
            [
                ('M', '4', '1, 3, 6', '0.5417', '1', '0.75'),
                ('N', '1', '5', '0.2000', '0', '1.00'),
                ('O', '0', 'None', '-', '-', '-'),
            ],
            nums=(1, 3, 4, 5),
            caption='O remains in eligible return counts, even though its rank metrics in this protocol are undefined.',
        ),
        mathbox(
            'MAP@10 = (0.541667 + 0.200000) / 2 = 0.370833',
            'Hit@1 = (1 + 0) / 2 = 0.50',
            'Mean Recall@10 = (3/4 + 1/1) / 2 = 0.875',
            'Pooled pair recall = (3 + 1) / (4 + 1) = 0.80',
            title='Two ways of averaging recall',
            caption='The first gives each positive molecule equal weight. The second gives each measured active association equal weight.',
        ),
        sub(
            'Apply the same principle across periods',
            'For the Independent kernel study, the earlier MAP is 0.704325 on 3,518 positives. The later MAP is 0.671951 on 14,631 positives. Multiply each mean by its positive count before combining.',
        ),
        mathbox(
            '(3,518 × 0.704325 + 14,631 × 0.671951) / 18,149 ≈ 0.678226',
            title='Pooled development MAP@10   /   subject to rounding',
        ),
        note(
            'What an unweighted mean would do',
            'The simple average of those two period means is 0.688138. It would assign half the weight to the earlier cohort, which supplied only about a fifth of the positive queries.',
        ),
        label='Worked metric   /   Averaging',
    )


def preference():
    return page(
        11,
        'Count weak returns and order the pairs',
        'Suppose molecule M also has a third weak target beyond rank ten. Four active targets and three weak targets create twelve ordered comparisons.',
        'P20 · joint/TANIMOTO_EVIDENCE.md, joint/SIGNAL_EVIDENCE.md   /   Illustrative mixed query',
        table(
            [27, 18, 18, 20, 17],
            ['Active position', 'Weak 2', 'Weak 8', 'Weak out', 'Credit'],
            [
                ('Rank 1', '1', '1', '1', '3'),
                ('Rank 3', '0', '1', '1', '2'),
                ('Rank 6', '0', '1', '1', '2'),
                ('Outside ten', '0', '0', '0.5', '0.5'),
            ],
            nums=(1, 2, 3, 4),
            caption='One point for an active ranked above a weak target. Half a point when both are outside the reported list. No unmeasured pair appears in this table.',
        ),
        mathbox(
            'Preference for M = (3 + 2 + 2 + 0.5) / 12 = 0.625',
            title='Within-molecule active-weak preference',
            caption='Average the per-molecule fractions over queries with both signs. Pooling every pair comparison directly would give a much larger weight to densely studied molecules.',
        ),
        sub(
            'How many weak returns?',
            'M has two measured weak returns in ten and zero at rank one. It returns two thirds of its known weak records. Those are three different summaries. A report labelled Weak@10 needs an explicit unit and denominator.',
        ),
        sub(
            'What happens if rank eight is replaced by an unknown?',
            'The weak count falls from two to one. AP and active recall stay fixed. The outside active now ties two outside weak targets, increasing the credit sum from 7.5 to 8.0. Preference rises to 0.6667.',
        ),
        note(
            'A scientific trap',
            'That last improvement requires no newly recovered active and no measurement of the replacement. Show active recovery, weak returns and the unmeasured share beside any selectivity claim.',
        ),
        label='Worked metric   /   Measured selectivity',
    )


def rocplot(c, w, h):
    x, y = 38, 161
    d = 153
    for i in range(4):
        x0 = x + i * d / 3
        y0 = y - i * d / 3
        line(c, x0, y - d, x0, y, CELADON)
        line(c, x, y0, x + d, y0, CELADON)
        lab = ('0', '1/3', '2/3', '1')[i]
        text(c, x0, y + 15, lab, R, 10.5, GREY, 'center')
        text(c, x - 8, y0 + 3, lab, R, 10.5, GREY, 'right')
    line(c, x, y - d, x, y, GREY)
    line(c, x, y, x + d, y, GREY)
    line(c, x, y, x + d, y - d, STONE, 0.95, (3, 3))
    a, b = 0, 0
    for aa, bb in [(0, 1), (1, 1), (1, 2), (1, 3), (2, 3), (3, 3)]:
        line(c, x + a * 51, y - b * 51, x + aa * 51, y - bb * 51, JADE, 2.4)
        circ(c, x + aa * 51, y - bb * 51, 3.1, JADE)
        a, b = aa, bb
    text(c, x + d / 2, 196, 'False-positive rate', B, 11.4, GREY, 'center')
    text(c, 236, 16, 'True-positive rate rises vertically', B, 12.9, FOREST)
    paragraph(
        c,
        236,
        26,
        262,
        'Lower the score threshold one row at a time. A positive moves the curve up by one third. A negative moves it right by one third.',
        R,
        12,
        15.2,
    )
    text(c, 236, 100, 'Area under the ROC curve', B, 12.9, FOREST)
    paragraph(
        c,
        236,
        110,
        260,
        'There are nine positive-negative comparisons. The first positive wins three. The other two win two each. Seven wins give AUROC = 7/9 = 0.7778.',
        R,
        12,
        15.2,
    )


def binary():
    return page(
        11,
        'Evaluate scored molecule-protein pairs',
        'For a pair classifier, score each pair in a defined test table. A positive can represent activity or a reported link. Read the dataset definition before interpreting its alternative.',
        'P20 · crossed/README.md, competition/RECORD.md   /   Illustrative six-pair test',
        table(
            [19, 13, 13, 13, 14, 14, 14],
            ['Rank', '1', '2', '3', '4', '5', '6'],
            [
                ('Score', '0.95', '0.90', '0.76', '0.62', '0.55', '0.10'),
                ('Label', '+', '−', '+', '+', '−', '−'),
            ],
            nums=(1, 2, 3, 4, 5, 6),
        ),
        mathbox(
            'Pair AP = (1/1 + 2/3 + 3/4) / 3 = 0.8056',
            title='Average precision across all scored pairs',
            caption='This example has no tied scores. Precision is sampled at each positive. A trapezoidal area under a precision-recall curve can use another convention.',
        ),
        figure(
            200,
            rocplot,
            'ROC means receiver operating characteristic. Each axis is a fraction of its own class. Exact score ties receive half credit in the pairwise AUROC interpretation.',
        ),
        sub(
            'Why AP and AUROC can move differently',
            'The first rewards finding positives near the top and depends on the fraction of positives in the test table. The second compares positive and negative scores across thresholds. Changing the sampled non-reports can change both values.',
        ),
        note(
            'Do not combine these units',
            'Pair AP ranks a specified set of pairs together. Catalogue MAP@10 averages many rankings, one per compound against the eligible proteins. Neither is a dose estimate.',
        ),
        label='Worked metric   /   AP and AUROC',
    )


def paired():
    return page(
        11,
        'Read an effect with its uncertainty',
        'A comparison is paired when the same cases receive both methods. Compare each case with itself before combining the differences.',
        'P20 · joint/ENSEMBLE_EVIDENCE.md, joint/TANIMOTO_EVIDENCE.md, competition/RECORD.md',
        sub(
            'An example with correlated molecules',
            'Suppose a paper reports 40 close analogues and only one of them is substantially different. Counting 40 rows as 40 independent experiments overstates precision. Where study components connect these molecules, keep the component together when resampling.',
        ),
        flow(
            [
                ('Pair', 'Same query'),
                ('Group', 'Linked studies'),
                ('Resample', 'Whole groups'),
                ('Read range', 'Paired change'),
            ]
        ),
        table(
            [29, 26, 19, 26],
            ['Joint average against kernel', 'Entered ten', 'Left ten', 'Net change'],
            [
                ('Active pairs', '263', '39', '+224'),
                ('Weak pairs', '103', '132', '−29'),
            ],
            nums=(1, 2, 3),
            caption='These changes occur in the later period. The earlier period uses the same forecasts. Gross changes are larger than their net differences.',
        ),
        mathbox(
            '224 / 18,323 × 1,000 = 12.23 additional actives per 1,000',
            '95% paired percentile interval     +1.06 to +32.31 per 1,000',
            title='8,000 resamples of 1,322 linked components',
            caption='The rankings are held fixed in this resampling. It estimates variation across the sampled groups, leaving training and library construction unchanged.',
        ),
        sub(
            'Two endpoints give different answers',
            'The pooled MAP difference of +0.000902 has a paired range from −0.003387 to +0.005192. The additional active count is a stronger argument for the average than its mean precision difference. Neither interval adjusts for every model tried.',
        ),
        note(
            'A reporting rule',
            'A confidence interval spanning zero can include practically interesting effects in either direction. Quote its endpoints and the estimated gain. Avoid interpreting it as proof of equivalence.',
        ),
        label='Statistical interpretation   /   Paired designs',
    )


def joint_plot(c, w, h):
    lo, hi = 0.64, 0.72
    x0 = 150
    d = 279

    def at(x):
        return x0 + d * (x - lo) / (hi - lo)

    for k in range(5):
        v = 0.64 + k * 0.02
        x = at(v)
        line(c, x, 19, x, 135, CELADON)
        text(c, x, 12, f'{v:.2f}', R, 10.7, GREY, 'center')
    for k, (title, a, b) in enumerate(
        [
            ('Protein posterior', 0.652460, 0.697349),
            ('Compressed', 0.663578, 0.703233),
            ('Full kernel', 0.678226, 0.709592),
            ('Equal average', 0.675950, 0.710494),
        ]
    ):
        y = 35 + k * 29
        text(c, 0, y + 4, title, B, 12.2, FOREST)
        line(c, at(a), y, at(b), y, SAGE, 2)
        circ(c, at(a), y, 4.5, WHITE, FOREST, 1.55)
        circ(c, at(b), y, 4.5, JADE)
        text(c, w - 3, y + 4, f'+{(b - a):.5f}', B, 11.5, FOREST, 'right')
    circ(c, 112, 154, 4.5, WHITE, FOREST, 1.55)
    text(c, 123, 158, 'Independent Prediction', R, 11.7, GREY)
    circ(c, 281, 154, 4.5, JADE)
    text(c, 292, 158, 'Joint Prediction, two rounds', R, 11.7, GREY)


def established():
    return page(
        11,
        'Earlier Established development controls',
        'These Phase XX estimates compare earlier components. The results use structure processing and role-specific prediction with a library for each period and role.',
        'P20 · joint/TANIMOTO_EVIDENCE.md, joint/ENSEMBLE_EVIDENCE.md',
        figure(
            164,
            joint_plot,
            'Pooled MAP@10 on 18,149 positive queries. The right column gives the Joint change against each model’s own Independent input. Each dot is an observed estimate.',
        ),
        table(
            [29, 18, 18, 17, 18],
            ['Model and context', 'Later MAP', 'Pooled MAP', 'Active first', 'Weak first'],
            [
                ('Kernel, Independent', '.671951', '.678226', '11,479', '1,399'),
                ('Kernel, one round', '.710219', '.709077', '12,130', '1,568'),
                ('Kernel, two rounds', '.710858', '.709592', '12,122', '1,606'),
                ('Average, Independent', '.669128', '.675950', '11,398', '1,382'),
                ('Average, two rounds', '.711978', '.710494', '12,115', '1,567'),
            ],
            nums=(1, 2, 3, 4),
            font=11.3,
            caption='First-position counts cover all 21,841 eligible queries. For example, 12,122 / 18,149 = 0.6679 is the two-round kernel Hit@1 on positives.',
        ),
        sub(
            'How much came from the second round?',
            'Both rounds together add 0.031366 MAP over the Independent kernel, with a paired 95% range of 0.021351 to 0.041380. The second alone adds 0.000515 with range −0.001651 to 0.002682. It returned eight fewer active leaders and 38 more weak leaders than one round.',
        ),
        note(
            'Translation to a real screen',
            'The research interface accepts up to 512 rows. These results use larger held development libraries and a specific period mix. They cannot forecast the accuracy of a six-compound submission.',
        ),
        label='Development evidence   /   Established coverage',
    )


def alignment():
    return page(
        11,
        'Does protein alignment help?',
        'A useful intervention preserves historical ligand evidence and changes which proteins receive a biological relation. A direct-only arm asks a related but different question.',
        'P20 · native/RECEPTOR_ABLATION.md, joint/SIGNAL_EVIDENCE.md',
        table(
            [34, 19, 18, 29],
            ['Later molecular inputs', 'Independent', 'Joint', 'Independent active / weak in ten'],
            [
                ('Local chemistry', '.662520', '.708006', '13,794 / 6,406'),
                ('Protein aligned', '.668001', '.707565', '14,008 / 6,706'),
                ('Protein reassigned', '.663628', '.708265', '13,806 / 6,592'),
                ('Assay panel', '.666975', '.709630', '13,896 / 6,676'),
                ('Protein and panel', '.671065', '.711183', '14,113 / 6,708'),
                ('Reassigned plus panel', '.668069', '.709961', '13,919 / 6,618'),
                ('Retained full inputs', '.671951', '.710858', '14,199 / 6,687'),
            ],
            nums=(1, 2, 3),
            caption='MAP@10 on 14,631 later positives. Counts on all 18,323 eligible molecules. The same chemical support and 112-offer budget apply.',
        ),
        mathbox(
            'Aligned − reassigned, Independent       +0.004373',
            'Aligned − reassigned, Joint                    −0.000700',
            'Change in the contrast after voting         −0.005073',
            title='Two contrasts on the same query set',
            caption='Paired 95% range for the Independent contrast [+0.000963, +0.007783]. For the change after voting [−0.008716, −0.001430].',
        ),
        sub(
            'What this tests',
            'Correct alignment recovers 202 additional active and 114 additional weak pairs for Independent Prediction. Some useful information may overlap with chemistry shared through the library. That is a hypothesis about the mechanism. The peer graph is fixed and can itself contain protein evidence.',
        ),
        note(
            'Scope of the ablation',
            'This changes specified molecular channels. A whole-system biology-off test would also remove biological influence on all nominations, learned policies and peer construction, then refit the affected components.',
        ),
        label='Development evidence   /   Biological contribution',
    )


def distance():
    return page(
        11,
        'Where biology recovered extra targets',
        'For each measured pair, ask how similar the molecule is to the closest historical active for that very protein. A low similarity makes the usual analogue argument harder.',
        'P20 · biology/README.md, native/KERNEL_DISTANCE.md',
        sub('Experiment A   /   The earlier protein-posterior comparison'),
        table(
            [43, 17, 17, 23],
            ['Primary similarity below 0.30', 'Direct', 'Aligned', 'Change'],
            [
                ('5,266 active pairs returned in ten', '1,168', '1,572', '+7.67 pp'),
                ('5,907 weak pairs returned in ten', '707', '999', '+4.94 pp'),
                ('3,402 single-active queries, MAP', '.169665', '.201532', '+.031867'),
            ],
            nums=(1, 2, 3),
            caption='Both periods combined. The single-active subset spans 665 study groups and 377 proteins. The paired interval for its MAP gain is +0.000821 to +0.062914. pp denotes percentage points.',
        ),
        sub(
            'Experiment B   /   Later kernel with support-matched reassignment',
            'The later population contains 4,263 distant active and 5,274 distant weak pairs. Correct protein assignment added 176 active and 108 weak returns at ten in this band. It lost eight active first positions there.',
        ),
        mathbox(
            '176 / 4,263 = 4.13 percentage points in active recovery',
            '176 / 202 = 87.1% of the net active gain across distances',
            title='Answering two different questions with the same numerator',
            caption='Among proteins available to both placements, this band still yielded 163 extra actives and 85 extra weak returns. Reordering and admission therefore matter alongside nomination.',
        ),
        sub(
            'Chemical novelty is distinct from protein novelty',
            'Across distances, targets with at least 500 historical actives accounted for 153 of the 202 net additional actives. It is possible to gain on distant chemistry at well-studied targets. The two subgroup counts overlap and cannot be added.',
        ),
        note(
            'When the subgroup becomes visible',
            'Distance to an active at the correct target uses the later answer. It is a diagnostic after evaluation. Selecting queries by this condition before issuing a live result would require knowing what to predict.',
        ),
        label='Development evidence   /   Chemical novelty',
    )


def split_map(c, w, h):
    x0 = 48
    sz = 34
    for i in range(4):
        text(c, x0 + sz * (i + 0.5), 32, chr(65 + i), B, 11.8, FOREST, 'center')
        text(c, 32, 40 + i * sz + 20, str(i + 1), B, 11.8, FOREST, 'center')
        for j in range(4):
            cross = (i == 1) + (j == 2)
            col = [CELADON, WARM, FOREST][cross]
            rect(c, x0 + j * sz, 40 + i * sz, sz - 2, sz - 2, col)
            text(
                c,
                x0 + j * sz + 16,
                40 + i * sz + 20,
                ['fit', '×', 'test'][cross],
                B,
                11.2,
                [FOREST, WARN, WHITE][cross],
                'center',
            )
    text(c, x0, 12, 'PROTEIN PARTITIONS', B, 10.2, JADE)
    text(c, 18, 188, 'Rows 1-4 group compounds', R, 11, GREY)
    text(c, 219, 28, 'Hold drug group 2 and protein group C', B, 13.3, FOREST)
    paragraph(
        c,
        219,
        39,
        277,
        'The single dark cell is scored. The other six positions in its row or column are excluded. Training is permitted only in the remaining nine cells.',
        R,
        12,
        15.5,
    )
    text(c, 219, 125, 'Sixteen choices per allocation', B, 13.3, FOREST)
    paragraph(
        c,
        219,
        136,
        277,
        'Move the test cell to cover all combinations. Six repeated allocations give 96 evaluations on overlapping source records.',
        R,
        12,
        15.5,
    )


def crossed():
    return page(
        11,
        'What double-cold evaluation excludes',
        'For a scored pair, withhold both its compound partition and its protein partition from fitting. Excluding the pair alone would leave examples for both partners.',
        'P20 · crossed/README.md, crossed/DUAL_GRAPH.md   /   P22 · evidence/crossed/README.md',
        figure(
            193,
            split_map,
            'This drawing shows eligibility by cell. It does not imply that the cells contain equal numbers of observations.',
        ),
        table(
            [38, 15, 15, 16, 16],
            ['BindingDB variant', 'AUROC', 'AP', 'Within drug', 'Within protein'],
            [
                ('Historical midpoint', '.693958', '.577738', '.615773', '.560424'),
                ('Protein adjustment', '.710392', '.585931', '.659506', '.570676'),
                ('Binary chemical increment', '.712380', '.584716', '.659506', '.564520'),
                ('Conditional variant', '.708534', '.585299', '.659506', '.575738'),
            ],
            nums=(1, 2, 3, 4),
            font=11.1,
            caption='14,928 measured development records. Average the 16 cell estimates inside each allocation and then the six allocation estimates. The last two models are exploratory.',
        ),
        sub(
            'Why choose different winners?',
            'The binary increment gains 0.018422 AUROC over the midpoint. Within a fixed protein, the conditional alternative ranks compounds better. Within-drug discrimination gives equal weight to each mixed molecule in a cell and asks how often its preferred protein is correct.',
        ),
        note(
            'Phase XXII at the same split',
            'On BindingDB a reassigned control blend reached 0.712639 but lowered within-drug ordering to 0.656044. On 9,766 BioSNAP pairs the conditional blend moved AUROC from 0.846976 to 0.847356. Its difference interval crosses zero. These small gains leave generalisation open.',
        ),
        label='Generalisation   /   Unseen compounds and proteins',
    )


def omissions():
    return page(
        11,
        'Can omitted proteins earn a place?',
        'A restricted ranking tells us whether a model can distinguish unfamiliar proteins from one another. The full contest also asks if they can displace established targets.',
        'P20 · admission/FAMILY_HOLDOUT.md, admission/TENSOR_RESULTS.md',
        table(
            [25, 23, 26, 26],
            ['Omission', 'Condition', 'Full active / weak', 'Held only active / weak'],
            [
                ('Protein', 'Coupled', '319 / 353', '1,466 / 1,140'),
                ('Protein', 'Project later', '297 / 350', '1,525 / 1,164'),
                ('Protein', 'Reassigned', '47 / 44', '572 / 281'),
                ('Family', 'Coupled', '8 / 1', '326 / 393'),
                ('Family', 'Project later', '1 / 3', '323 / 388'),
                ('Family', 'Reassigned', '1 / 0', '231 / 152'),
            ],
            nums=(2, 3),
            caption='Counts at ten for omitted targets. Full competition uses 2,117 eligible proteins. The restriction changes the competitor set. Study-linked chemistry and papers are also excluded during fitting.',
        ),
        sub(
            'When relatives are allowed',
            'The protein-only study includes 7,373 measured active and 5,318 weak pairs. Coupled regression learns across proteins during fitting. Relative to separate fits projected afterwards, it returns 22 additional actives at full depth with a group range of +0.53 to +43.47. Its restricted active count drops by 59.',
        ),
        sub(
            'When entire families leave',
            'Across the five smaller family partitions, 189 receptors from 107 family components contribute 4,404 active and 3,631 weak pairs. Seven of the eight full-depth coupled hits concern O60341. Removing a single successful series can erase most of the apparent effect.',
        ),
        note(
            'What is worth pursuing?',
            'A method can improve score alignment against established competition even as its restricted ordering deteriorates. For the next calibration study, report both outcomes, the number of distinct proteins recovered, and the cost to established hits.',
        ),
        label='Generalisation   /   Held proteins and families',
    )


def temporal():
    return page(
        11,
        'Does a later evidence bank help?',
        'Temporal validation restricts training evidence to an earlier time and reads outcomes from a later one. The population called unfamiliar is defined relative to the earlier bank.',
        'P18 · RESULTS.md, community/predict18.py   /   P20 · reviewed.py',
        flow(
            [
                ('Through 2023', 'Historical anchor'),
                ('2024', '22,294 training'),
                ('Seven folds', 'Update features'),
                ('2025', 'Read outcomes'),
            ]
        ),
        table(
            [35, 20, 21, 24],
            ['2025 comparison', 'Supported MAP', 'Originally unfamiliar', 'Supported active / weak'],
            [
                ('Through 2023', '.62927', '.35201', '13,715 / 2,694'),
                ('Protected refresh', '.67462', '.43995', '14,504 / 2,534'),
                ('Independent recovery', '.67988', '.43995', '14,661 / 2,526'),
                ('Independent Balanced', '.67803', '.43995', '14,597 / 2,412'),
                ('Joint tail', '.68107', '.45464', '14,788 / 2,568'),
                ('Joint consensus', '.68437', '.45772', '14,712 / 2,453'),
            ],
            nums=(1, 2, 3),
            font=11.3,
            caption='Supported panel 21,470 queries with 17,884 positive. Originally unfamiliar panel 471 with 282 positive. The corrected Joint tail and consensus are distinct. The research interface exposes the tail.',
        ),
        sub(
            'A genuine benefit of refreshing history',
            'The supported gain from 0.62927 to 0.67462 is 0.04535 with paired range 0.00561 to 0.10257. The updated system benefits from newly available observations. For originally unfamiliar proteins, some recipients now have new data.',
        ),
        sub(
            'A weaker result for proteins still lacking evidence',
            'Among 210 positive queries whose originally unfamiliar protein still lacked new measurements, MAP moved from 0.26619 to 0.25746. The protected Joint tail gained 25 unfamiliar active hits, all from a single patent series.',
        ),
        note(
            'The claim these data support',
            'The annual update improved retrospective recovery for this roster. Neither the aggregate unfamiliar gain nor the larger catalogue establishes general success without prior observations. The 2025 window has already informed development.',
        ),
        label='Temporal evaluation   /   Annual update',
    )


def transfer():
    return page(
        11,
        'Why the training recipe changes the claim',
        'A biological feature can be useful under one optimisation regime and harmful under another. Compare aligned and reassigned versions under matched conditions.',
        'P20 · transfer/README.md, transfer/ANCHORED.md, transfer/OPPOSED.md',
        table(
            [36, 16, 16, 16, 16],
            ['Fitting procedure', 'Seeds', 'Chemistry', 'Moved', 'Aligned'],
            [
                ('Direct dense fit', '3', '.613655', '.639567', '.585896'),
                ('Frozen ligand encoder', '3', '.644269', '.641473', '.661420'),
                ('Fresh initialisations', '5', '.645855', '.644600', '.652787'),
                ('Measured weak penalty', '5', '.635957', '.632909', '.644918'),
            ],
            nums=(1, 2, 3, 4),
            font=11.2,
            caption='MAP@10 on 17,810 positive queries from 21,395 eligible 2025 molecules after 75 alerts. All 1,593 historically supported proteins compete. Moved denotes support-matched reassignment.',
        ),
        sub(
            'Read the contrasts carefully',
            'Freezing the ligand encoder holds its learned representation fixed while the protein mechanism is fitted. The aligned gain over reassignment is +0.019947 [0.003955, 0.037892]. Under five fresh starts it becomes +0.008187 [−0.001899, 0.019353]. Both describe the selected training procedures.',
        ),
        sub(
            'What happened to regional protein information?',
            'A comparison of selected regions with control regions gave +0.042535 in the first study and −0.007748 after stabilising training. A local pocket representation can be a reasonable hypothesis even when this particular comparison proves fragile.',
        ),
        sub(
            'How did integration fare?',
            'A separate protected comparison kept 17,884 positive queries. Its best last-place change reached 0.691946 versus 0.691868. Neither five-seed family surpassed the stronger reference. A useful standalone signal may contribute little once the surrounding system has similar information.',
        ),
        note(
            'Practical lesson',
            'First isolate a mechanism, then check different initialisations, then integrate under a fixed policy. Keep the same evaluation cohort at each head-to-head step.',
        ),
        label='Temporal evaluation   /   Biological mechanism',
    )


def response():
    return page(
        11,
        'Which question about response?',
        'Measuring whether a model ranks proteins for one drug differs from ranking drugs for one protein. A model may handle one direction better.',
        'P20 · response/TRANSFER.md   /   competition/RECORD.md',
        table(
            [34, 17, 16, 16, 17],
            ['Matched intersection', 'Choice', 'Paired', 'Atlas pIC50', 'Atlas pKd'],
            [
                ('168 mixed drugs', '.848434', '.840931', '.835795', '.670496'),
                ('351 mixed proteins', '.712915', '.736888', '.716877', '.778019'),
                ('480 drug pairs', '.801126', '.804428', '.727797', '.908486'),
            ],
            nums=(1, 2, 3, 4),
            font=11.4,
            caption='First two rows give macro AUROC, one vote per mixed drug or protein. The last row uses reversal accuracy averaged within drug pairs. Choice and Paired are experimental heads.',
        ),
        sub(
            'The comparison changes direction',
            'Choice ranks proteins for a drug with AUROC 0.848434 against 0.762598 for the PPB3 refit. The paired difference is +0.08584 [0.04210, 0.12957]. Against Atlas mean pIC50 the estimated difference is +0.01264 [−0.03269, +0.05797]. Endpoint-specific Atlas heads remain stronger on their individual panels.',
        ),
        mathbox(
            'Contrast = [s(A, P) − s(A, Q)] − [s(B, P) − s(B, Q)]',
            'Example = (0.8 − 0.2) − (0.3 − 0.7) = +1.0',
            title='A reversal across two drugs A, B and two proteins P, Q',
            caption='A favours P and B favours Q. A score depending only on drug or only on protein would cancel in this contrast. A correct contrast sign need not mean that both individual preferences are correct.',
        ),
        note(
            'What is deployed?',
            'The response field uses the separate model from Chapter 7. These specialist comparisons illustrate the scientific trade-off. They do not assign the Choice or Paired performance to the returned response margin.',
        ),
        label='Measured response   /   Orientation of a comparison',
    )


def competitors():
    return page(
        11,
        'How to read a competitive scoreboard',
        'Start by reconstructing a single row. Identify the opponent version, training resources, target universe, development population, metric and decision rule.',
        'P20 · competition/RECORD.md, competition/evidence/revisited.tsv',
        table(
            [34, 24, 17, 25],
            ['Example from the archive', 'Opponent', 'AIGIS', 'Reading'],
            [
                (
                    'Original 100 drugs, recovered pairs',
                    'PPB3 mean 273',
                    '274',
                    'Different histories. Difference range −30.9 to +33.3.',
                ),
                (
                    'Clean 100, Hit@1',
                    'PPB3 refits .51',
                    '.51',
                    'Common training restriction. Three gains, three losses.',
                ),
                (
                    'ChEMBL 16, sampled AP',
                    'SwissTargetPrediction 2014 .902339',
                    '.933821',
                    '1,797 pairs and 212 queries. Training differs.',
                ),
                (
                    'Kd, 29 mixed panels, preference',
                    'ConPLex .525999',
                    '.370895',
                    'Nine documents. The weak-risk policy still trails.',
                ),
                (
                    'PKIS1, 364 shared kinases, MAP@10',
                    'PPB3 mean .599805',
                    '.391145',
                    '123 informative compounds of 184. Different resources.',
                ),
            ],
            font=11.25,
            caption='Each row uses a historical AIGIS procedure under its own protocol. The updated software requires its own matched evaluation.',
        ),
        sub(
            'What the historical count means',
            'The 23 December register counted one result per eligible panel, competitor and metric. Of 480 comparisons, 448 estimates were higher in the favourable direction, nine tied and 23 trailed. Several rows reuse cases and some opponents are local controls. The production column was empty.',
        ),
        sub(
            'What changed in follow-up',
            'Revisiting only those 23 deficits yielded ten favourable estimates, one tie, ten remaining deficits and two unscored comparisons. The other 457 rows were not all rerun. Adding the recovered wins to the old total would hide model changes and possible regressions.',
        ),
        note(
            'Check an apparent victory',
            'The 0.712380 BindingDB AUROC on 14,928 development records cannot settle the quoted DrugCMF result on a separate 1,779-case challenge. A missing matched comparison stays open.',
        ),
        label='Literature and competitors   /   Claim discipline',
    )


def sheets():
    from production import comparison, fidelity
    return [
        populations(),
        ap(),
        meanap(),
        preference(),
        binary(),
        paired(),
        study_interval(),
        comparison(),
        fidelity(),
        established(),
        alignment(),
        distance(),
        crossed(),
        omissions(),
        temporal(),
        transfer(),
        response(),
        competitors(),
        change_prior(),
        reversal(),
        weighting(),
        panels(),
        workload(),
        paired_transfer(),
    ]


def study_interval():
    return page(
        11,
        'Calculate an interval by study group',
        'Several later comparisons use a second uncertainty calculation. It keeps every molecule in the mean and permits dependence within study groups. The group is the unit of uncertainty.',
        'P20 · native/carrier_eval20.py · interval   /   P22 · evidence/response_voting/paired.tsv',
        sub(
            'Start from the paired differences',
            'For each positive molecule take the new AP@10 minus its matched baseline AP@10. Suppose six such differences occur in three study groups. Their total is 0.18, giving a mean change of 0.03.',
        ),
        table(
            [12, 37, 10, 18, 23],
            ['Group', 'Changes in AP', 'Size', 'Sum', 'Residual'],
            [
                ('A', '+0.12, +0.06', '2', '+0.18', '+0.12'),
                ('B', '+0.03, −0.03, +0.06', '3', '+0.06', '−0.03'),
                ('C', '−0.06', '1', '−0.06', '−0.09'),
            ],
            nums=(2, 3, 4),
            font=11.5,
            caption='Illustrative differences. Each group residual is its sum minus its size times the overall mean. For B this is 0.06 − 3 × 0.03 = −0.03.',
        ),
        mathbox(
            'SE = √[G / (G − 1) × Σ residual²] / n',
            'SE = √[1.5 × (0.12² + 0.03² + 0.09²)] / 6 = 0.031225',
            'Half-width = 4.30265 × 0.031225 = 0.13435',
            '95% interval = 0.03 ± 0.13435 = [−0.10435, +0.16435]',
            title='Cluster-adjusted standard error for n rows in G groups',
            caption='The two-sided Student multiplier uses G − 1 degrees of freedom. With just three groups the interval is wide and the approximation itself is fragile. With one group this calculation supplies no interval.',
        ),
        sub(
            'Check dependence on a large group',
            'Leaving out B gives (0.18 − 0.06) / (6 − 3) = 0.04. Leaving out A gives zero. These are sensitivity checks on the fixed predictions, without refitting the model.',
        ),
        note(
            'How this applies to Agreement',
            'Its later MAP comparison has 14,631 positive queries in 1,050 contributing groups. The active-count comparison includes 18,323 queries in 1,322 groups. Joint links can span study groups. These intervals condition on the chosen library and the fitted rankings.',
        ),
        label='Statistical interpretation   /   Worked interval',
    )
