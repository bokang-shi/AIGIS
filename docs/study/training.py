"""Separate the offline statistical objects, targets and exclusions from runtime scoring."""

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    SILVER,
    SOFT,
    STONE,
    WARM,
    WARN,
    WHITE,
    B,
    R,
    arrow,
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
from workshop import training_loss


def maps(c, w, h):
    x0, x1, x2 = 0, 167, 349

    def card(x, y, d, title, subtitle, tone=FOG):
        rect(c, x, y, d, 47, tone)
        text(c, x + d / 2, y + 18, title, B, 12.6, FOREST, 'center', d - 16)
        text(c, x + d / 2, y + 35, subtitle, R, 10.95, GREY, 'center', d - 12)

    for xx, txt in [(0, 'KNOWN AT PREPARATION'), (167, 'WHAT IS STORED'), (349, 'FOR A NEW REQUEST')]:
        text(c, xx, 10, txt, B, 10.4, JADE)
    for i, (a, b, j, k, m, n) in enumerate(
        [
            (
                'Reference profiles',
                'Fingerprints and assays',
                'Searchable banks',
                'Identities and roles',
                'Recompute similarity',
                'Query to references',
            ),
            (
                'Protein knowledge',
                'Sequence and annotations',
                'Aligned maps',
                'Relations and masks',
                'Project evidence',
                'Query-specific donors',
            ),
            (
                'Training examples',
                'Groups and outcomes',
                'Fitted parameters',
                'Trees, kernels, networks',
                'Calculate scores',
                'No labels supplied',
            ),
            (
                'Development choices',
                'Model comparisons',
                'Policy settings',
                'Budgets and safeguards',
                'Choose the route',
                'Apply selected policy',
            ),
        ]
    ):
        yy = 24 + i * 67
        card(x0, yy, 143, a, b)
        card(x1, yy, 158, j, k, CELADON)
        card(x2, yy, 154, m, n)
        arrow(c, 144, yy + 23, 166, yy + 23)
        arrow(c, 326, yy + 23, 348, yy + 23)


def lineage():
    return page(
        10,
        'What is learned, stored and computed?',
        'Inference is the calculation for a new query. It uses several kinds of saved state. Copying weights alone would leave the system unable to reconstruct its evidence.',
        'P20 · native/KERNEL_RESULTS.md, joint/forecast_service20.py, CANDIDATE.md   /   P18 · RESULTS.md',
        figure(
            275,
            maps,
            'Rows are conceptual dependencies. The fitted model also needs the same protein order, feature meanings and input standardisation as its banks.',
        ),
        sub(
            'Learned parameters and fixed policy choices',
            'A tree’s split threshold and leaf value result from minimising a training loss. A ridge coefficient solves a regularised regression problem. Neural weights follow gradients. Other decisions, such as reserving 16 challenger positions or protecting three Selective leaders, are fixed at runtime and may have been chosen by comparing development results.',
        ),
        sub(
            'Why the distinction matters',
            'Suppose the coefficients are unchanged but a new ligand enters the reference bank. Its similarity, calibrated rarity and downstream nominations can all change. Suppose instead the software changes the target order while the fitted arrays stay in place. Scores can then attach to the wrong accessions. Both changes require explicit versioning.',
        ),
        note(
            'What never needs a user label',
            'A fresh prediction needs the structure, request choices and authorised model assets. The held query’s activity, evaluation rank and membership in an experimental subgroup must stay outside the feature calculation.',
        ),
        label='Learning system   /   Three timescales',
    )


def labels():
    return page(
        10,
        'One assay table creates several targets',
        'A measurement is a record of experimental attention as well as a biological observation. Different fitted heads answer different statistical questions about that record.',
        'P20 · native/carrier_fit20.py, chemical_measure20.py, chemical_train20.py   /   docs/phase17_ligands.md',
        table(
            [26, 16, 17, 18, 23],
            ['Pair status', 'Report', 'Active', 'Weak', 'Sign fit'],
            [
                ('Measured active', '1', '1', '0', '1'),
                ('Measured weak', '1', '0', '1', '0'),
                ('Unmeasured', '0', '0', '0', 'Excluded'),
            ],
            nums=(1, 2, 3, 4),
            caption='Supervised three-state example after adjudication. The broad historical census additionally has unsigned exposure and ambiguous records. Check the label source for each task.',
        ),
        sub(
            'Two meanings of zero',
            'For an active-return objective, zero means there is no adjudicated active label here. For the measured-sign objective, zero means an actual weak report. The latter excludes unmeasured pairs. A classifier trained on returns therefore models both the measurement process and activity.',
        ),
        mathbox(
            'P(recorded active | x) = P(record | x) × P(active | record, x)',
            '0.80 × 0.30 = 0.24              0.20 × 0.90 = 0.18',
            title='Two illustrative proteins with the same molecule',
            caption='The second protein has greater conditional activity and lower expected active recovery. The ranking can reverse depending on the training objective.',
        ),
        sub(
            'Concentrations need a protocol',
            'In the documented Phase XVII historical channels, 100 nM is on the active side of 1,000 nM. A measurement of 20,000 nM is on the weak side of 10,000 nM. An exact 3,000 nM value clears neither threshold. Endpoint, censoring and repeated-record agreement also matter.',
        ),
        note(
            'Keep the source convention',
            'The threshold example illustrates that channel definition. The current learners consume prepared cohort labels and historical roles. A missing assay, a conflict, an intermediate value and an untested hypothesis are different observations.',
        ),
        label='Training targets   /   Label semantics',
    )


def partition(c, w, h):
    x0 = 153
    d = 83
    for i in range(4):
        text(c, x0 + d * i + d / 2, 14, 'Role ' + str(i), B, 12.4, FOREST, 'center')
    for j, row in enumerate(
        [
            ('Build features for 1', ['held', 'receiver', 'fit', 'fit']),
            ('Build features for 2', ['held', 'fit', 'receiver', 'fit']),
            ('Build features for 3', ['held', 'fit', 'fit', 'receiver']),
            ('Fit final placement', ['held', 'learn', 'learn', 'learn']),
            ('Evaluate on role 0', ['test', 'omit', 'omit', 'omit']),
        ]
    ):
        y = 27 + j * 42 + (12 if j > 2 else 0)
        text(c, 0, y + 20, row[0], B, 11.7, FOREST)
        for k, key in enumerate(row[1]):
            xx = x0 + d * k
            fill = {'held': WARM, 'fit': CELADON, 'receiver': JADE, 'learn': FOG, 'test': FOREST, 'omit': SOFT}[key]
            fg = {'held': WARN, 'receiver': WHITE, 'test': WHITE, 'omit': STONE}.get(key, FOREST)
            label = {'omit': '-', 'fit': 'fit', 'learn': 'train', 'receiver': 'receive'}.get(key, key)
            rect(c, xx, y, d - 5, 31, fill)
            text(c, xx + (d - 5) / 2, y + 20, label, B, 12, fg, 'center')
    line(c, 0, 153, w, 153, SILVER)
    text(c, 0, h - 4, 'The three kernel fits that excluded role 0 contribute to its held score.', R, 11.1, GREY)


def omission():
    return page(
        10,
        'Why omit two groups of molecules at once?',
        'Split connected study groups into four roles. A role is a development fold. Each of the four takes a turn as the outer evaluation role.',
        'P20 · native/KERNEL_RESULTS.md, chemical_train20.py, chemical_measure20.py',
        figure(
            271,
            partition,
            'An example with outer role 0. A receiving row obtains lower-level predictions from a fit that excluded its own role and the outer role. Green fit cells indicate training data.',
        ),
        sub(
            'The leakage problem',
            'A placement model can learn to trust a first-stage score that was made artificially sharp by seeing its own training label. It could also absorb information about the evaluation role through the first-stage fit. Both pathways must be blocked.',
        ),
        sub(
            'The implementation',
            'For receiver role g and outer role k, build carrier, posterior and chemistry features excluding both roles. Use outcomes for g only when fitting placement. The calibration reference also excludes the receiving identity and its connected study component. Repeat for the other two receiver roles, then fit one placement model.',
        ),
        note(
            'Why six kernel fits suffice',
            'Omitting roles 0 and 1 gives the same support membership as omitting 1 and 0. Four choose two gives six unordered pairs. The resulting fits have 9,160 to 9,163 training molecules each.',
        ),
        label='Validation   /   Nested omission',
    )


def softmax_fit():
    return page(
        10,
        'A loss over a list of proteins',
        'A loss measures how far a prediction misses its training target. The carrier list model allocates one unit of target mass across the proteins that meet its objective.',
        'P20 · native/carrier_fit20.py, carrier20.py, CARRIERS.md',
        mathbox(
            'pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)       L = −w Σᵢ yᵢ ln pᵢ',
            'gradientᵢ = w(pᵢ − yᵢ)           diagonal curvatureᵢ = wpᵢ(1 − pᵢ)',
            title='One molecule, 2,117 competing positions',
            caption='The raw margin z becomes a normalised distribution p. Each eligible target gets equal truth mass y. The query weight w controls its overall influence.',
        ),
        table(
            [18, 25, 20, 18, 19],
            ['Protein', 'Observation', 'Expected y', 'Current p', 'p − y'],
            [
                ('A', 'Active', '0.5', '0.50', '0.00'),
                ('B', 'Weak', '0', '0.25', '+0.25'),
                ('C', 'Active', '0.5', '0.20', '−0.30'),
                ('D', 'Unknown', '0', '0.05', '+0.05'),
            ],
            nums=(2, 3, 4),
            caption='Illustration reduced to four positions, active objective and unit weight. A negative gradient for C favours raising its margin. The four gradients sum to zero.',
        ),
        mathbox(
            'L = −0.5 ln(0.50) − 0.5 ln(0.20) = 1.1513',
            'If all measured reports count, y = (1/3, 1/3, 1/3, 0)',
            'L = −[ln(0.50) + ln(0.25) + ln(0.20)] / 3 = 1.2296',
            title='Change the objective and the same distribution has another loss',
        ),
        para(
            'The active objective skips molecules without actives. The Reports version targets all measured positions. The group weight before rescaling is min(1, √(48 / group size)). A 192-query group gives each query half the initial weight of a 48-query group.'
        ),
        note(
            'Why include the weak pair in Reports?',
            'A recorded weak measurement still identifies a studied target. The separate sign model can then ask how much of that experimental attention supports activity.',
        ),
        label='Optimisation   /   Carrier list',
    )


def sample():
    return page(
        10,
        'Which pairs reach the binary learner?',
        'A binary loss can ask whether a pair is measurably active, whether it has a reported active return, or whether it has any report. The data selection changes the question.',
        'P20 · native/carrier_fit20.py, admission/arc20.py, admission/dual_train20.py',
        sub(
            'Measured-sign fit',
            'Take recorded active and weak pairs only. Split the molecule’s group-adjusted weight equally among its measured targets. A query with 20 labels has one twentieth of its weight on each pair. This prevents a single heavily assayed molecule from dominating the fit.',
        ),
        mathbox(
            'L = −[y ln p + (1 − y) ln(1 − p)]',
            'For p = 0.80,  active costs 0.2231 and weak costs 1.6094',
            title='Binary cross-entropy   /   illustrative response prediction',
            caption='A confident response estimate that contradicts the measured sign incurs a large penalty. A query without measured signs supplies no such training pairs.',
        ),
        sub(
            'Active-return heads used for direct and projected evidence',
            'The historical dual trainer retains all measured outcomes and samples the many unknown competitors. It oversamples targets ranked highly by upstream orders because these are plausible confounders. Inverse sampling weights compensate for unequal retention.',
        ),
        table(
            [51, 24, 25],
            ['Source, in priority order', 'Keep probability', 'Inverse weight'],
            [
                ('Any measured pair', '1.000', '1.00'),
                ('Unknown in any first seven', '0.550', '1.82'),
                ('Other unknown in any first 23', '0.145', '6.90'),
                ('Remaining unknown', '0.016', '62.50'),
            ],
            nums=(1, 2),
            caption='Illustration of the later training rule before the group factor. With 1,000 remaining unknowns, expect 16 kept rows each representing 62.5 rows.',
        ),
        note(
            'What weighting can fix',
            'Weighting corrects this computational sampling scheme in expectation. It cannot correct all the reasons experimentalists chose to measure some proteins far more often than others.',
        ),
        label='Optimisation   /   Sampling and weights',
    )


def target():
    return page(
        10,
        'Train placement against the full truth',
        'A placement fit sees only the short list. Its target keeps the number of known active labels on the supervised axis, including positives outside the short list.',
        'P20 · native/chemical_train20.py, chemical_live20.py, chemical_measure20.py',
        mathbox(
            'yᵢ = 1[active at i] / max(1, number of actives for the query)',
            'w = (1 + group size / 46)⁻⁰·⁵⁵',
            'L = −w Σᵢ [yᵢ ln pᵢ + (1 − yᵢ) ln(1 − pᵢ)]',
            title='Cross-entropy over the 112 offers',
            caption='The p values here are individual sigmoid outputs during fitting. The scoring worker later normalises across offers for the molecular distribution.',
        ),
        table(
            [30, 22, 48],
            ['Illustrative target', 'Training y', 'Reason'],
            [
                ('P, active inside', '1/3', 'There are three actives across the full axis.'),
                ('Q, active inside', '1/3', 'The missed third target still counts.'),
                ('R, active outside', 'No row', 'Cannot receive gradient at this stage.'),
                ('Other 110 inside', '0 each', 'No active label among these entries.'),
            ],
            nums=(1,),
        ),
        para(
            'The offered truth mass sums to 2/3. If P receives 0.40, its loss before weighting is −(ln 0.40)/3 − 2(ln 0.60)/3 = 0.6460. A molecule with no known active has zero targets throughout this loss. It can still influence calibration.'
        ),
        sub(
            'Why not force the two hits to share a full unit?',
            'That would reward a model as though the entire truth were accessible. Here missed nominations reduce the mass available to the learner. They cannot be repaired simply by raising the scores of the remaining proteins.',
        ),
        note(
            'Distinguish the two optimisation problems',
            'The carrier list fit uses a single softmax competition. Placement uses independent fractional targets and a binary-style loss. Interchanging their raw output scales would change the meaning of subsequent features.',
        ),
        label='Optimisation   /   Learned admission',
    )


def budgets():
    return page(
        10,
        'What was actually optimised?',
        'A boosting round adds a small decision tree. The learning rate scales its contribution. A limit on leaves restricts how finely it can subdivide the feature space.',
        'P20 · carrier_fit20.py, dual_train20.py, chemical_train20.py, joint/pair_training20.py',
        table(
            [31, 13, 12, 14, 30],
            ['Established head', 'Rounds', 'Rate', 'Leaves', 'Objective'],
            [
                ('Carrier list', '74', '0.170', '23', 'Weighted list loss over 2,117 targets.'),
                ('Carrier sign', '118', '0.065', '23', 'Measured binary response only.'),
                ('Direct or projected return', '156', '0.067', '13', 'Binary active return with sampled competitors.'),
                ('Full placement', '170', '0.055', '17', 'Fractional cross-entropy on 112 offers.'),
                ('Joint edge', '110', '0.080', '25', 'Shared measured target across a directed pair.'),
            ],
            nums=(1, 2, 3),
        ),
        sub(
            'Why regularisation helps',
            'A small leaf may represent one unusually successful study. Larger minimum leaf populations and L2 shrinkage resist overconfident corrections. The placement trainer caps depth at six, requires 160 examples per leaf, uses a 0.70 feature fraction and applies L2 regularisation of 3.7.',
        ),
        mathbox(
            'Approximate leaf update = −learning rate × Σg / (Σh + λ)',
            'If Σg = −10, Σh = 6.3 and λ = 3.7, then Δ = +0.055',
            title='Second-order intuition   /   illustrative aggregated gradients',
            caption='g measures the loss slope and h its curvature. An extra 0.055 is added to a raw margin. Real fits also have eligibility rules, split search and update limits.',
        ),
        note(
            'A different class of model',
            'The chemical kernel has no tree depth or boosting rounds. It solves a regularised linear system over molecule similarities with ridge 0.25, then stores quantised coefficients. The neural response and reviewed graph use gradients through networks.',
        ),
        label='Parameters   /   Model families',
    )


def reviewer():
    return page(
        10,
        'Train the reviewed library model',
        'Seven separate 2024 library partitions constrain who can exchange evidence. The later 2025 comparison uses a different set of molecules.',
        'P18 · community/train18.py, community/net18.py, RESULTS.md',
        sub(
            'Four supervised questions and a ranking term',
            'On each valid candidate, predict a record, a measured active and a measured weak return. Fit the conditional active head only where a sign is known. A fifth term encourages measured actives to outrank other candidates. The terms share the neural representation from Chapter 8.',
        ),
        mathbox(
            'zᵢ = active logitᵢ + 0.45 ln sigmoid(conditional logitᵢ)',
            'R = −Σ over active i of ln softmax(z)ᵢ / max(1, A)',
            'L = Lrecord + Lactive + 1.40 Lconditional + 0.95 Lweak + 1.75 R',
            title='Graph training objective before the group and multiplicity correction',
            caption='A is the number of valid active slots. Each L term is the corresponding summed binary cross-entropy. The softmax excludes empty slots.',
        ),
        table(
            [35, 65],
            ['Control', 'Implemented choice'],
            [
                (
                    'Training roster',
                    '22,294 queries before the historical veto. Keep neighbour edges within matched folds.',
                ),
                (
                    'Parameter updates',
                    '19 epochs of AdamW with batches of 224. Peak learning rate 0.0025 in a one-cycle schedule.',
                ),
                (
                    'Stability',
                    'Weight decay 0.018 and gradient norm cap 1.8. Downweight study groups above 120 and queries with many active slots.',
                ),
                (
                    'Averaging',
                    'Three fitted networks using seeds 97103, 377779 and 732301. Average the sigmoid outputs per slot.',
                ),
            ],
        ),
        note(
            'Why the training graph is constrained',
            'Labels are available during optimisation and chemical relatives cluster by study. Building one graph across every fold would give a route for excluded examples to affect learned states. A new unlabelled library supplies its own graph.',
        ),
        label='Optimisation   /   Reviewed Joint Prediction',
    )


def deploy():
    return page(
        10,
        'Which fits see a new structure?',
        'The calibrated computation uses different fits for held development queries and new structures. The learned ordering follows the same held-role principle.',
        'P20 · joint/forecast_service20.py, native/chemical_live20.py, native/KERNEL_RESULTS.md',
        table(
            [29, 34, 37],
            ['Component', 'Evaluate a held role k', 'New cleared request'],
            [
                (
                    'Carrier trees',
                    'Use the list and sign trees fitted without k.',
                    'Average four raw margins per head before transforming them.',
                ),
                ('Conditional models', 'Apply the estimates omitting k.', 'Use the four-role estimate.'),
                ('Chemical support', 'Average the three kernels trained without k.', 'Use all six omitted-pair fits.'),
                (
                    'Placement model',
                    'Use the learner that omitted k.',
                    'Use all four learners and average their margins.',
                ),
                (
                    'Joint edge',
                    'The fit for the omitted role.',
                    'Apply consistency within each fit and average the four edge estimates.',
                ),
                (
                    'Objective',
                    'Apply the selected ranking policy.',
                    'Reuse the selected policy. No fitting on request rows.',
                ),
            ],
        ),
        sub(
            'Why a simple replay can be invalid',
            'For a molecule from role 0, a fit omitting only roles 1 and 2 may have used its measurements. Scoring that molecule with all six kernels would give the installed system information unavailable to a truly new query. The installation uses overlap controls. A retrospective evaluator must use the matching omitted-role artefacts.',
        ),
        sub(
            'What a successful installation test proves',
            'A checked request proves that a particular bundle read the inputs, ran, and wrote outputs consistent with its contract. Agreement on existing fixtures is useful regression evidence. Neither establishes an out-of-sample score for the all-role mean.',
        ),
        note(
            'A clean dissertation sentence',
            '“I measured the performance of a grouped, role-omitted development procedure. For new compounds, the research software aggregates the corresponding fitted models and enforces separate identity checks.”',
        ),
        label='Deployment   /   Held roles and the mean procedure',
    )


def sheets():
    return [
        lineage(),
        labels(),
        omission(),
        softmax_fit(),
        sample(),
        target(),
        budgets(),
        reviewer(),
        training_loss(),
        deploy(),
    ]
