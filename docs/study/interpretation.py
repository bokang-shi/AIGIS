"""Worked decisions and transfer experiments on previously examined panels."""

import csv

from layout import (
    FOREST,
    GREY,
    JADE,
    ROOT,
    SILVER,
    WARN,
    B,
    R,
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

CHOICE = ROOT / 'research/phase22/evidence/h6'


def preference():
    return page(
        11,
        'Recognise an opposite preference',
        'Two ligands were tested against the same two receptors. Ligand i prefers A. Ligand j prefers B. Three scientifically different questions can now be asked of the same pair of predictions.',
        'P22 · studies/choice/six19.py · totals, weights   /   evidence/h6/nested_a/summary.tsv',
        mathbox(
            's = score(A) − score(B)',
            'c(x) = 1 for x > 0,    0.5 for x = 0,    0 otherwise',
            'Individual choices     c(sᵢ) and c(−sⱼ)',
            'Opposite ordering      c(sᵢ − sⱼ)',
            'Both signs correct     c(sᵢ) × c(−sⱼ)',
            title='A larger margin favours receptor A',
        ),
        table(
            [16, 16, 24, 21, 23],
            ['Margin i', 'Margin j', 'Two choices', 'Ordering', 'Both signs'],
            [
                ('+0.70', '+0.20', '1 and 0', '1', '0'),
                ('+0.70', '−0.20', '1 and 1', '1', '1'),
                ('+0.20', '+0.20', '1 and 0', '0.5', '0'),
                ('0', '0', '0.5 and 0.5', '0.5', '0.25'),
            ],
            nums=(0, 1, 3, 4),
            font=11.2,
            pad=4.4,
            caption='Illustrative scores. Adding 0.4 to both margins in the second row makes the second choice wrong and leaves the order unchanged. A common bias can hide in an ordering metric.',
        ),
        table(
            [40, 20, 20, 20],
            ['Six-screen development study', 'Choice', 'Ordering', 'Both signs'],
            [
                ('Historical ordinary model', '.808551', '.831946', '.559227'),
                ('PPB3 mean', '.814402', '.840202', '.515302'),
                ('PPB4 active maximum', '.817919', '.823141', '.505457'),
                ('Fixed donor average', '.806097', '.843063', '.575623'),
                ('Selected for ordering', '.803826', '.846179', '.576899'),
                ('Selected for both signs', '.807602', '.840211', '.579637'),
            ],
            nums=(1, 2, 3),
            font=11.2,
            pad=4.15,
            caption='84,578 choices and 162,821 opposite-preference records arise from 1,329 registered query identifiers. The same ligand can appear many times. The final two rows come from different development selections.',
        ),
        note(
            'Which task has improved?',
            'AIGIS improved the relative order of opposing preferences. Both PPB approaches still lead the individual choice column. These methods use different training histories.',
        ),
        label='Pharmacology   /   Reversal study 1',
    )


def reversal_arms(c, w, h):
    with (CHOICE / 'nested_a/arms.tsv').open(encoding='utf-8', newline='') as f:
        rows = {(r['arm'], r['method']): r for r in csv.DictReader(f, delimiter='\t')}
    center = 301
    scale = 2360
    text(c, 0, 13, 'Screen', B, 11.7, FOREST)
    text(c, 119, 13, 'Reversals', B, 11.7, FOREST, 'right')
    text(c, center - 70, 13, 'PPB3 higher', B, 11.7, WARN, 'center')
    text(c, center + 71, 13, 'AIGIS higher', B, 11.7, FOREST, 'center')
    text(c, w - 1, 13, 'Difference', B, 11.7, FOREST, 'right')
    for k in range(6):
        i = str(k + 1)
        p = rows[i, 'PPB3']
        q = rows[i, 'explore_order_reverse_16_0.3_all_0.95']
        d = float(q['order']) - float(p['order'])
        yy = 32 + 20 * k
        col = JADE if d >= 0 else WARN
        text(c, 13, yy + 4, i, B, 11.9, GREY)
        text(c, 119, yy + 4, f'{int(p["reversals"]):,}', R, 12.2, GREY, 'right')
        rect(c, min(center, center + d * scale), yy - 5, abs(d) * scale, 10, col)
        text(c, w - 1, yy + 4, f'{d:+.5f}'.replace('-', '−'), B, 11.9, col, 'right')
    line(c, center, 21, center, 144, SILVER, 1.1)


def weighting():
    return page(
        11,
        'Why the weighting changes the winner',
        'Keep every prediction fixed. Should a large screen have more influence simply because it supplies many receptor comparisons? The answer changes the meaning of the result.',
        'P22 · evidence/h6/weighting.tsv, nested_a/arms.tsv, nested_a/paired.tsv   /   studies/choice/nested22.py',
        figure(
            148,
            reversal_arms,
            'Reversal ordering for the selected AIGIS rule minus PPB3, balancing target pairs within each screen. Screen 4 alone contributes 116,277 / 162,821 = 71.4% of all reversal records.',
        ),
        table(
            [43, 19, 19, 19],
            ['Unit receiving equal weight', 'PPB3', 'AIGIS', 'Change'],
            [
                ('Screens, then receptor pairs', '.840202', '.846179', '+.005977'),
                ('Screens, raw means within each', '.847061', '.851291', '+.004230'),
                ('Every reversal record', '.932816', '.894295', '−.038521'),
            ],
            nums=(1, 2, 3),
            font=11.4,
            caption='The first row is the registered comparison. It averages the six differences in the chart. It gives a pair with a long series the same total weight as a pair with few observations in that screen. Individual choice instead balances panels within screens.',
        ),
        sub(
            'Quantify the uncertainty',
            'Under the registered weighting, the selected AIGIS rule gains 0.014233 over its historical ordinary model, with a conditional 95% interval of 0.009691 to 0.018776. Against PPB3 the interval runs from −0.004836 to +0.016790. Omitting one screen at a time gives changes from −0.002356 to +0.017081.',
        ),
        sub(
            'Repeat the selection honestly',
            'The 0.846179 result is the development maximum across 642 settings. In a nested analysis the inner loop withholds another screen for selection and removes shared chemical groups. Selecting by mean change yielded 0.836072. Averaging its top twelve gave 0.839440.',
        ),
        note(
            'Supervisor question',
            'Which number would you quote for a fresh screen? Describe how the rule will be chosen for that screen. A retrospective maximum omits this step, and its conditional interval omits selection and refitting uncertainty.',
        ),
        label='Pharmacology   /   Reversal study 2',
    )


def workload():
    return page(
        11,
        'Compare thresholds and equal follow-up',
        'A team can examine only 1,629 ligand–protein pairs. A different team will follow every positive call. These teams need different evidence even when they share an ordered list.',
        'P22 · evidence/f5/RESULTS.md, work/classification.tsv, work/equal.tsv   /   BioSNAP held-protein development',
        sub(
            'Fix the evaluation population first',
            'The 5,340 scored pairs contain 2,578 reports and 2,762 sampled non-reports. All 436 proteins are absent from the 19,375 training pairs. This panel measures recovery of reported associations. The sampled pairs have no requirement for experimentally measured weak binding.',
        ),
        table(
            [34, 22, 15, 14, 15],
            ['Model', 'Reports / calls', 'Precision', 'Recall', 'MCC'],
            [
                ('Komet, three starts', '1,540 / 1,629', '.945365', '.597362', '.613342'),
                ('AIGIS, historical', '1,973 / 2,148', '.918529', '.765322', '.715350'),
                ('Support average', '2,045 / 2,255', '.906874', '.793251', '.725611'),
                ('Disagreement penalty', '1,790 / 1,872', '.956197', '.694337', '.696069'),
            ],
            nums=(1, 2, 3, 4),
            font=11.1,
            pad=4.5,
            caption='Each row uses its own threshold maximising Matthews correlation coefficient (MCC) on 2,768 validation pairs. Equal scores stay together. Tied optima retain the highest threshold. A score at the threshold counts as positive.',
        ),
        mathbox(
            'Precision at 1,629 calls = reports among the first 1,629 / 1,629',
            'Komet             1,540 / 1,629 = 0.945365',
            'Support average   1,594 / 1,629 = 0.978514',
            'Difference        54 / 1,629 ≈ 3.31 percentage points',
            title='Hold effort at the observed Komet call count',
            caption='The support average recovers 54 extra reports, with a paired 95% interval from 7.4 to 134.5. Two historical AIGIS mixtures already recovered 1,590. The additional four reports are uncertain.',
        ),
        sub(
            'Why a precision claim needs a calibration check',
            'Only one validation row has a protein absent from training. The disagreement penalty usually sees one eligible model bank on validation and six on the scored pairs. It can change the effective threshold across panels.',
        ),
        note(
            'Read the two conclusions separately',
            'The equal-budget result favours the support average in this exploratory comparison. At separately chosen thresholds the disagreement penalty gains 1.08 precision points over Komet. Its paired interval spans −0.63 to +2.80 points.',
        ),
        label='Pair classification   /   Worked comparison',
    )


def paired_transfer():
    return page(
        11,
        'Test what the protein adds to a pair',
        'A ligand-only scoring rule can separate easy molecules from hard ones. Ask it to choose between two unseen proteins for exactly the same ligand and the limitation becomes visible.',
        'P22 · evidence/f5/RESULTS.md, contrasts/paired.tsv, conditional_witness   /   Experiment I, ordinary fits',
        sub(
            'Build a treatment and two controls',
            'Fit the same learning procedure on historical reports and sampled non-reports. Begin with 74 chemical and ligand-history inputs. Add 387 fields comparing the queried receptor with eligible historical receptors. Remove the queried protein’s own support before computing those features.',
        ),
        table(
            [30, 17, 16, 18, 19],
            ['Receptor evidence', 'AUROC', 'AP', 'Within ligand', 'Within protein'],
            [
                ('None', '.7588', '.7394', '.5052', '.8129'),
                ('Reassigned', '.8473', '.8504', '.7208', '.8516'),
                ('Same ligand only', '.8746', '.8869', '.7192', '.8900'),
                ('Other ligands only', '.9183', '.9211', '.8572', '.8898'),
                ('Both sources aligned', '.9310', '.9377', '.8729', '.9127'),
            ],
            nums=(1, 2, 3, 4),
            font=11.15,
            pad=4.4,
            caption='5,340 BioSNAP pairs. The within-group columns average ordering scores over 770 molecular connectivity groups and 422 proteins with both classes. The reassignment control rotates receptor descriptors within frequency bands.',
        ),
        mathbox(
            'Aligned − ligand only       0.931042 − 0.758843 = 0.172199',
            'Aligned − reassigned        0.931042 − 0.847316 ≈ 0.083726',
            'Aligned − other ligands     0.931042 − 0.918264 ≈ 0.012779',
            title='Three AUROC differences from the same model',
            caption='Differences use unrounded scores. Alignment gains 0.0837 over reassignment, with a paired 95% interval from 0.0572 to 0.1103. Reassignment preserves information about receptor exposure and similarity.',
        ),
        sub(
            'Why did the ligand-only score exceed one half?',
            'One connectivity group can contain several ligand identifiers. Restrict to 768 exact identifiers containing both classes and the ligand-only score becomes exactly 0.5000. The reassigned and aligned alternatives give 0.7205 and 0.8718.',
        ),
        note(
            'Match the claim to the experiment',
            'This controlled pair experiment supports transfer of receptor information. Adding these fields to a model already using protein evidence gave only about +0.0031 AUROC. Neither result measures an end-to-end change in the ten-target product.',
        ),
        label='Biological attribution   /   Conditional ordering',
    )


def panels():
    return page(
        11,
        'When both measured targets are missing',
        'A study of binding affinity supplies a second example of weighting. Here each molecule has measured active and weak receptors. Each predictor may return only ten of 2,117 targets.',
        'P22 · evidence/h1/README.md, metrics.tsv, pair_audit.tsv, drop_two.tsv   /   Historical affinity development',
        sub(
            'Revisit the historical Kd comparison',
            'A panel groups one drug, paper and endpoint. Earlier retrieval put active above weak with average panel credit 0.370895. A conservative rule combined endorsements across historical rankings with tighter family and similarity tests. That raised the panel mean to 0.810550, compared with 0.525999 for ConPLex.',
        ),
        table(
            [44, 18, 19, 19],
            ['Outcome in a top-ten list', 'Pairs', 'Credit', 'Sum'],
            [
                ('Only the active returns', '200', '1', '200'),
                ('Only the weak returns', '1', '0', '0'),
                ('Both, active first', '5', '1', '5'),
                ('Both, weak first', '2', '0', '0'),
                ('Neither returns', '14,449', '0.5', '7,224.5'),
            ],
            nums=(1, 2, 3),
            font=11.65,
            pad=4.85,
            caption='29 Kd panels from nine papers. Seven of 14,657 pair comparisons actually test the order of two returned proteins. Most pairs supply half credit to the AIGIS method.',
        ),
        mathbox(
            'Equal pair credit   (200 + 5 + 7,224.5) / 14,657 = 0.506891',
            'ConPLex             (119 + 14,538 / 2) / 14,657 = 0.504059',
            'Difference          0.506891 − 0.504059 = 0.002832',
            title='Give each comparison equal weight instead of each panel',
            caption='A panel can contribute a very large number of tied comparisons. The panel and pair means answer different questions about the same rankings.',
        ),
        sub(
            'Check influence at the paper level',
            'The two largest papers contribute 21 of the 29 panels. Without both, the remaining panel means are 0.563244 for AIGIS and 0.594246 for ConPLex. Removing any single paper still leaves a numerical advantage.',
        ),
        note(
            'Retrieve first, then order',
            'The conservative AIGIS rule recovered 622 of 1,141 Kd actives with 30 of 180 measured weak returns. Those counts support a retrieval claim. The seven comparisons with both proteins present provide little information about ordering.',
        ),
        label='Pharmacology   /   Panel sensitivity',
    )


def change_prior():
    return page(
        11,
        'A different population can change the order',
        'The 100-drug experiment asks whether the number of historical reports for a molecule can be inferred without reading its outcomes. This is a separate study on the broad ChEMBL catalogue.',
        'P22 · evidence/c2/BREADTH.md, reporting/metrics.tsv, reporting/paired.tsv, reporting/breadth.tsv',
        sub(
            'Learn three possible reporting patterns',
            'The model reads 340 fields for each of 24 nominees. It estimates how likely the molecule is to have one, two to four, or at least five reports. For each target, it also estimates three conditional membership scores, one per pattern.',
        ),
        table(
            [25, 20, 17, 19, 19],
            ['Reports', 'D training', 'Weight h', 'Target A', 'Target B'],
            [
                ('One', '8,444', '0.50', '0.80', '0.10'),
                ('Two to four', '4,688', '0.35', '0.40', '0.50'),
                ('At least five', '692', '0.15', '0.20', '0.88'),
            ],
            nums=(1, 2, 3, 4),
            font=11.6,
            caption='The D training counts are real. The weights and conditional scores are illustrative. Each training frequency f is its class count divided by 13,824.',
        ),
        mathbox(
            'Original A = 0.50 × 0.80 + 0.35 × 0.40 + 0.15 × 0.20 = 0.570',
            'Original B = 0.50 × 0.10 + 0.35 × 0.50 + 0.15 × 0.88 = 0.357',
            'h / √f ≈ (0.63975, 0.60102, 0.67043)',
            'Normalised weights ≈ (0.33474, 0.31447, 0.35079)',
            'Reweighted A ≈ 0.46374            Reweighted B ≈ 0.49941',
            title='Mild shift towards broader profiles',
            caption='The model can now prefer B without changing either set of conditional predictions. The new weights express an assumption about reporting patterns. No known count for this query enters the calculation.',
        ),
        sub(
            'What happened on the 100 drugs?',
            'Reordering the historical ten gave 53 first hits under this prespecified rule. The unmodified mixture and the matched PPB3 refit each gave 51. An exploratory equal prior reached 54. The paired 95% interval for 53 versus PPB3 runs from −2.83 to +6.73 percentage points.',
        ),
        note(
            'Keep the contrary evidence',
            'Only 5% of training queries had five or more reports, compared with 42% of these drugs. The mild shift lost 125 first hits in grouped training comparisons. Choosing by those folds retained the earlier model with 49 hits on the 100 drugs.',
        ),
        label='Transfer   /   Worked change of prior',
    )
