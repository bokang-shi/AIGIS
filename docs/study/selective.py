"""Retrieval policy and the separate shift_odds measured-response model."""

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    STONE,
    WARN,
    WHITE,
    B,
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


def boundary(c, w, h):
    def box(x, y, d, title, desc, color=FOG):
        rect(c, x, y, d, 42, color)
        text(c, x + d / 2, y + 16, title, B, 12.5, FOREST, 'center', d - 9)
        text(c, x + d / 2, y + 32, desc, R, 11.1, GREY, 'center', d - 8)

    box(0, 0, 298, 'Retrieval', 'Independent or Joint Prediction', CELADON)
    box(322, 0, 181, 'Historical assays', 'Active and weak neighbours')
    box(0, 75, 127, 'Balanced', 'Keep the ranking')
    box(153, 75, 145, 'Selective', 'Reconsider the tail')
    box(321, 75, 182, 'Response model', 'Separate weights and axis')
    box(0, 151, 298, 'Final ten', 'Membership and order now fixed', CELADON)
    box(321, 151, 182, 'Optional annotation', 'Exact accession match', CELADON)
    for xx in [64, 225]:
        arrow(c, xx, 42, xx, 74)
        arrow(c, xx, 117, xx, 150)
    arrow(c, 385, 42, 282, 74)
    arrow(c, 412, 117, 412, 150)
    arrow(c, 299, 172, 320, 172)


def policy():
    return page(
        7,
        'Three uses of pharmacological evidence',
        'Pharmacology helps build the retrieval model, can change an established ranking under Selective and can annotate the final targets independently.',
        'P20 · candidate.py, selective_kernel.py, response/__init__.py   /   src/aigis/release/established.py',
        figure(
            195,
            boundary,
            'The retrieval arm on the left already uses historical signs. The separate response model receives the chemistry and the final accession list. It has no path back to ranking.',
        ),
        table(
            [26, 41, 33],
            ['Where', 'Question answered', 'Effect on the list'],
            [
                (
                    'Retrieval evidence',
                    'Which proteins have direct, transferred or learned support, including recorded signs?',
                    'Shapes nomination and placement in both objectives.',
                ),
                (
                    'Selective policy',
                    'Does a closer historically weak neighbour challenge an established return?',
                    'Can reorder and replace positions 4 to 10.',
                ),
                (
                    'Response margin',
                    'Where does a nominated protein lie on the model’s measured active-versus-weak scale for this molecule?',
                    'Annotates a target if covered. No change to order.',
                ),
            ],
            font=11.35,
        ),
        sub(
            'Two different requests',
            'A researcher who wants to avoid historical weak returns can choose Selective before scoring. A researcher who wants supplementary pharmacological context can request response with either established objective. Enabling the latter leaves the ranked list intact.',
        ),
        note(
            'Reviewed coverage has its own policy',
            'The 48-position calculation in this chapter is specific to established coverage. Reviewed Selective chooses an alternative Independent route. The reviewed release has no Joint Selective combination.',
        ),
        label='Stage 5   /   Evidence boundaries',
    )


def risk_curve(c, w, h):
    ox, oy, d, e = 37, 121, 257, 104
    for y in (0, 0.5, 1):
        line(c, ox, oy - e * y, ox + d, oy - e * y, CELADON)
        text(c, ox - 7, oy - e * y + 3.5, f'{y:.1f}', R, 10.4, GREY, 'right')
    for a in range(4):
        t = 0.2 * a
        xx = ox + d * t / 0.6
        text(c, xx, oy + 15, f'{t:.1f}', R, 10.6, GREY, 'center')
    line(c, ox, oy, ox + d, oy, GREY)
    line(c, ox, oy - e, ox, oy, GREY)

    def tr(x):
        return min(1, max(0, x))

    def fn(t, i):
        p = tr((t - 0.24) / 0.26)
        q = tr((t - 0.28) / 0.15)
        return [p, q, min(p, q)][i]

    for i, col in enumerate((STONE, WARN, FOREST)):
        for j in range(150):
            a, b = 0.6 * j / 150, 0.6 * (j + 1) / 150
            line(
                c,
                ox + d * j / 150,
                oy - e * fn(a, i),
                ox + d * (j + 1) / 150,
                oy - e * fn(b, i),
                col,
                0.85 if i < 2 else 2.25,
            )
    circ(c, ox + d * 0.43 / 0.6, oy - e * fn(0.43, 2), 3.6, JADE, WHITE, 0.8)
    text(c, ox, 9, 'Penalty components', B, 10.9, FOREST)
    text(c, ox + d / 2, oy + 32, 'Closest weak similarity w', B, 11, FOREST, 'center')
    for i, (col, name) in enumerate([(STONE, 'Weak proximity'), (WARN, 'Weak advantage'), (FOREST, 'Minimum of both')]):
        y = 36 + 24 * i
        line(c, 326, y - 4, 352, y - 4, col, 2.25 if i == 2 else 1.25)
        text(c, 361, y, name, B, 11.5, col)
    text(c, 326, 112, 'Here a = 0.28.', B, 11.6, FOREST)
    text(c, 326, 131, 'At w = 0.43 the risk is 0.731.', R, 11.2, GREY)


def penalty():
    return page(
        7,
        'How Selective challenges the tail',
        'Start with the current ten after any averaging or Joint voting. Add the 38 highest full-kernel molecular offers whose proteins are absent from the ten.',
        'P20 · selective_kernel.py · adjust   /   selectivity.py · Neighbours   /   closest20.cpp',
        sub(
            'Two historical searches per protein',
            'For each of the 48 panel proteins find the maximum primary Morgan Tanimoto to an active historical carrier, a, and to a weak carrier, w. Search the two sets separately. The nearest active and weak ligands may be different molecules. A missing match contributes zero.',
        ),
        mathbox(
            'clip(x) = min(1, max(0, x))',
            'risk = min{clip[(w − 0.24) / 0.26], clip[(w − a) / 0.15]}',
            'priority at slot j = ln sigmoid(zⱼ) − 1.6 × risk',
            caption='z is the full-kernel logit at the corresponding sorted molecular position. The first three displayed proteins keep their order. Stable sorting selects the other seven from the remaining panel.',
        ),
        figure(157, risk_curve),
        sub(
            'Why use the minimum?',
            'A weak match of 0.21 cannot trigger a penalty, even with no nearby active. A weak match of 0.55 also receives no penalty if the closest active scores 0.60. The rule requires both absolute weak proximity and an advantage over the active record.',
        ),
        note(
            'The cost follows a slot',
            'The model takes the first 48 full-kernel log-sigmoid values in descending order. It pairs them by slot with the ten decisions followed by the 38 additions. After Joint or averaging, the score spacing can come from a different protein at that position.',
        ),
        label='Stage 5   /   Selective policy',
    )


def slot():
    return page(
        7,
        'A replacement at rank ten',
        'Return to the Independent list in Chapter 5. Give only T12 a nonzero risk among the four candidates shown. The protected first three are unchanged.',
        'P20 · selective_kernel.py · adjust   /   src/aigis/release/established.py · _select',
        mathbox(
            'T12    a = 0.28       w = 0.43',
            'weak proximity = (0.43 − 0.24) / 0.26 = 0.730769',
            'weak advantage = (0.43 − 0.28) / 0.15 = 1.000000',
            'risk = 0.730769      penalty = 1.6 × 0.730769 = 1.169231',
            title='1   Check both conditions',
        ),
        table(
            [11, 18, 17, 21, 15, 18],
            ['Slot', 'Target', 'Margin', 'Log sigmoid', 'Penalty', 'Priority'],
            [
                (9, 'T09', '-1.07', '-1.36491', '0', '-1.36491'),
                (10, 'T12', '-1.29', '-1.53316', '1.16923', '-2.70239'),
                (11, 'T10', '-1.36', '-1.58846', '0', '-1.58846'),
                (12, 'T11', '-1.46', '-1.66883', '0', '-1.66883'),
            ],
            nums=(0, 2, 3, 4, 5),
            strong=(2,),
            caption='2   Apply the penalty. Assume the other eligible offers outside the ten have lower priority and that ranks four to nine stay ahead.',
        ),
        sub(
            '3. Take the highest seven unprotected priorities',
            'T10 now outranks T12 and becomes the tenth target. Its original molecular share remains 0.03345. This is why sorting a downloaded Selective result by its molecular score can fail to reproduce the issued list.',
        ),
        code(
            'Balanced    T01  T03  T02  T05  T04  T06  T08  T07  T09  T12',
            'Selective   T01  T03  T02  T05  T04  T06  T08  T07  T09  T10',
            title='Final order for this illustration',
        ),
        note(
            'What has been demonstrated?',
            'The rule can act on historical weak evidence and preserve the first three targets. It cannot establish whether T12 or T10 is active against this query without independent observations.',
        ),
        label='Stage 5   /   Numerical example',
    )


def risk_data():
    return page(
        7,
        'What Selective achieved in development',
        'Compare each model with its own Balanced order. All four comparisons use the same later cohort and preserve the leading three targets.',
        'P20 · biology/README.md   /   biology/evidence/ensemble/results.tsv, effects.tsv',
        table(
            [24, 17, 19, 20, 20],
            ['Model and mode', 'Objective', 'MAP@10', 'Active in ten', 'Weak in ten'],
            [
                ('Kernel, Ind.', 'Balanced', '0.671951', '14,199', '6,687'),
                ('Kernel, Ind.', 'Selective', '0.671692', '14,174', '6,430'),
                ('Kernel, Joint', 'Balanced', '0.710858', '14,687', '7,109'),
                ('Kernel, Joint', 'Selective', '0.710807', '14,679', '6,813'),
                ('Average, Ind.', 'Balanced', '0.669128', '14,264', '6,655'),
                ('Average, Ind.', 'Selective', '0.669017', '14,256', '6,397'),
                ('Average, Joint', 'Balanced', '0.711978', '14,911', '7,080'),
                ('Average, Joint', 'Selective', '0.711939', '14,909', '6,783'),
            ],
            nums=(2, 3, 4),
            strong=(7,),
            caption='Ind. denotes Independent Prediction. Later development includes 18,323 eligible molecules and 14,631 positive molecules. Full-role libraries were used for Joint Prediction.',
        ),
        sub(
            'Gross changes behind a small net cost',
            'With Joint averaging, Selective admitted 20 active records and removed 22. It added 44 weak records and removed 341. The result was two fewer active and 297 fewer weak returns. Per 1,000 molecules that is -0.11 active, with interval -1.14 to +0.92, and -16.21 weak, with interval -27.75 to -4.66.',
        ),
        sub(
            'Why the default remains Balanced',
            'The measured weakness of a replaced pair can be known while the replacement stays unmeasured. A group-dependent trade-off should be selected before evaluation. The Joint-average MAP difference was -0.000039 with interval -0.000211 to +0.000134.',
        ),
        note(
            'One sentence for a meeting',
            'In this inspected development cohort the Selective average reduced measured weak returns with a small net change in known active recovery. It did not establish improved experimental selectivity for an unseen molecule.',
        ),
        label='Stage 5   /   Development evidence',
    )


def experiments():
    return page(
        7,
        'What the response model learns from',
        'The optional model compares strong and weak measured responses on its own axis of 2,607 accessions. Its five input views have a different stereochemistry rule.',
        'Phase XIX archive · APPROVED_RESPONSE.md, response_design19.py   /   P19 · response/chemistry.py',
        sub(
            'A separate data history',
            'The approved-drug study started from 862,077 permitted non-approved ligands. It retained 639,648 high-confidence quantitative ChEMBL 34 records on single human proteins after identity checks and exclusion of documents used in the comparison.',
        ),
        table(
            [16, 42, 42],
            ['Endpoint', 'What is being summarised', 'Why preserve its identity'],
            [
                ('Ki', 'Inhibition constant.', 'An estimate tied to an inhibition model.'),
                ('Kd', 'Dissociation constant.', 'An equilibrium binding quantity.'),
                (
                    'IC50',
                    'Concentration giving half-maximal inhibition.',
                    'Can depend on assay conditions, such as substrate concentration.',
                ),
                (
                    'EC50',
                    'Concentration giving half-maximal effect.',
                    'A functional response can depend on the assay system.',
                ),
            ],
            caption='These are historical assay quantities. The returned margin has none of these physical units.',
        ),
        mathbox(
            'x = 3.5 − log₁₀(value in nM)',
            '100 nM → 1.5     1,000 nM → 0.5     10,000 nM → −0.5',
            title='Response-training coordinate',
            caption='The sign objective uses x at least 0.5 for active and at most -0.5 for weak, when the recorded bound permits that conclusion. The intermediate region can still train a continuous objective.',
        ),
        sub(
            'Different inputs can share a response',
            'The public request accepts one parent. The response encoder takes the largest parent and removes stereochemistry. Two stereoisomers can therefore have identical response inputs even if their retrieval fingerprints differ.',
        ),
        note(
            'Censoring carries information',
            'A report above 10,000 nM gives a one-sided constraint. Training preserves the inequality direction. Ambiguous bounds leave the sign unknown.',
        ),
        label='Stage 5   /   Response labels',
    )


def architecture(c, w, h):
    def node(x, y, d, title, desc, tone=FOG):
        rect(c, x, y, d, 42, tone)
        text(c, x + d / 2, y + 17, title, B, 12.3, FOREST, 'center', d - 8)
        text(c, x + d / 2, y + 32, desc, R, 10.9, GREY, 'center', d - 8)

    node(0, 0, 245, 'Five standardised bit views', '5 × 2,048 per molecule', CELADON)
    node(259, 0, 244, '2,607 protein positions', 'Identity and 192 relation values each', CELADON)
    arrow(c, 123, 42, 123, 61)
    arrow(c, 381, 42, 381, 61)
    node(0, 62, 245, 'Learned projections', '5 × 192 view features')
    node(259, 62, 244, 'Support-dependent protein state', '128 values split into 64 + 64')
    arrow(c, 123, 104, 123, 123)
    node(0, 124, 245, 'Concatenate and refine', '960 → 448 hidden values')
    arrow(c, 123, 166, 123, 188)
    arrow(c, 381, 104, 381, 188)
    node(
        0,
        189,
        503,
        'Eight target-specific channels and five molecular offsets',
        'Shared and per-view features combine with the protein state',
        CELADON,
    )
    arrow(c, w / 2, 231, w / 2, 252)
    node(
        0,
        253,
        503,
        'Four endpoint locations and four positive scales',
        'Decode the active and weak tails separately, then combine the endpoints',
    )


def neural():
    return page(
        7,
        'Inside the optional neural scorer',
        'The established retrieval ranker uses trees and kernels. The measured-response branch uses neural networks with their own molecular and protein representations.',
        'P19 · response/model.py · MoleculeResponse   /   P20 · response/model.py · EndpointModel',
        figure(296, architecture),
        sub(
            'Follow the molecular side',
            'Five learned projections convert the standardised fingerprints into view features. Layer normalisation stabilises the scale. SiLU is a smooth activation. A gated linear unit modulates a residual update to the 448-value representation. A second branch extracts local, 64-value evidence from each view.',
        ),
        sub(
            'Follow the protein side',
            'A learned identity vector and a projected relation vector each contribute to the protein state. The half used for values interacts with the molecular features. Concert also uses the complementary half to modulate the view-specific contribution for each output.',
        ),
        note(
            'What is frozen at inference?',
            'The checkpoint stores the bit statistics, target representations, projection matrices and learned weights. Dropout is disabled. The model computes all 2,607 protein scores for each authorised molecule and attaches the relevant values by exact accession.',
        ),
        label='Stage 5   /   Neural architecture',
    )


def protein():
    return page(
        7,
        'Where structural information enters',
        'The optional response branch compresses several protein similarity sources into a fixed 192-dimensional representation. This is a different biological mixture from Chapter 3.',
        'Phase XIX archive · response_basis19.py, view_attention19.py   /   P20 · response/model.py',
        table(
            [39, 16, 45],
            ['Similarity component', 'Weight', 'Source of information'],
            [
                ('Whole-sequence ESM', '0.36', 'Learned representation of the protein sequence.'),
                ('Domain-region ESM', '0.18', 'Representation pooled over available annotated regions.'),
                ('Pfam family overlap', '0.16', 'Shared domain annotations with frequency weighting.'),
                ('Molecular function', '0.08', 'Historical function indicators with a pre-2024 cutoff.'),
                (
                    'Cavity-region ESM',
                    '0.22',
                    'Representation pooled over residues selected for putative cavity regions.',
                ),
            ],
            nums=(1,),
            caption='The submatrix follows the response accessions. Masked or missing regions cannot supply reliable pair evidence. The weights specify construction of the representation.',
        ),
        sub(
            'From a similarity matrix to protein coordinates',
            'Centre and rescale the symmetric matrix. Retain its leading 192 positive eigenvalues and their eigenvectors. Scale each eigenvector by the square root of its eigenvalue, fix its sign convention and normalise each protein row. The resulting vectors approximate the chosen relationship geometry.',
        ),
        mathbox(
            'identity weight = √[c / (c + 11)]',
            'shared weight = 0.5 + 0.5 / √(1 + c / 40)',
            title='With historical support c',
            caption='At c = 0 the identity contribution vanishes and the shared weight is one. At c = 40 the weights are approximately 0.886 and 0.854. These weights scale vectors independently and need not sum to one.',
        ),
        note(
            'Structural context is indirect',
            'A cavity-region embedding summarises selected protein residues. It does not place the query in a binding pocket or establish a binding mode. Its presence in the model cannot by itself demonstrate an incremental gain over sequence.',
        ),
        label='Stage 5   /   Protein representation',
    )


def decoding():
    return page(
        7,
        'From eight channels to four endpoint tails',
        'For one molecule and protein the network produces intermediate values L0 to L7. A separate molecular branch contributes five offsets b0 to b4.',
        'P20 · response/model.py · EndpointModel.forward   /   response/__init__.py · mixed_margin',
        sub(
            'Decode a shared effect and four endpoint locations',
            'L0 and L1 are associated with the reporting and retrieval objectives. L2 contributes to a common response. L3 to L6 adjust it for each endpoint. L7 changes a positive spread parameter. The same molecular offsets are available at every protein.',
        ),
        mathbox(
            'common = L₂ + 0.36 b₀',
            'μₑ = common + 0.72 L₂₊ₑ + 0.28 bₑ        for e = 1, 2, 3, 4',
            'sₑ = 0.13 + 1.18 sigmoid(L₇ + widthₑ − 0.61)',
            caption='A location μ controls the centre of the fitted response distribution. A scale s controls how rapidly its tails change. A large scale is not a calibrated estimate of prediction uncertainty.',
        ),
        sub(
            'One endpoint, step by step',
            'Suppose L2 = 0.36 and b0 = 0.50. Then common = 0.54. For the first endpoint choose L3 = 0.50 and b1 = 0. The endpoint location is 0.54 + 0.36 = 0.90. Let its scale be 0.50.',
        ),
        mathbox(
            'positive tail = sigmoid[(μ − 0.5) / s] = sigmoid(0.8) = 0.68997',
            'weak tail = sigmoid[(−0.5 − μ) / s] = sigmoid(−2.8) = 0.05732',
            'intermediate mass = 1 − 0.68997 − 0.05732 = 0.25271',
            title='Illustrative logistic tails',
        ),
        note(
            'Why two tails?',
            'The active and weak categories are separated by an intermediate interval. The model compares the two extreme regions. Subtracting the active tail from one would incorrectly treat the intermediate region as weak.',
        ),
        label='Stage 5   /   Numerical response example',
    )


def mixing():
    return page(
        7,
        'Calculate a reported response margin',
        'The scorer combines endpoint tails within each model. It then standardises across all 2,607 protein positions for this molecule before averaging model variants.',
        'P20 · response/__init__.py · mixed_margin, MixedResponseScorer.score_packed   /   response/weights.json',
        table(
            [24, 18, 14, 22, 22],
            ['Endpoint', 'Location', 'Scale', 'Active tail', 'Weak tail'],
            [
                ('Ki', '0.90', '0.50', '0.68997', '0.05732'),
                ('Kd', '0.40', '0.50', '0.45017', '0.14185'),
                ('IC50', '0.10', '0.50', '0.31003', '0.23148'),
                ('EC50', '-0.30', '0.50', '0.16798', '0.40131'),
                ('Sum', '', '', '1.61815', '0.83196'),
            ],
            nums=(1, 2, 3, 4),
            strong=(4,),
            caption='Illustration for one protein in one variant. Equal endpoint weights cancel in the ratio. The code evaluates a difference of log-sums for numerical stability.',
        ),
        mathbox(
            'mixed log-odds = ln(1.61815 / 0.83196) = 0.66525',
            'standardised margin = (0.66525 − 0.12) / 0.60 = 0.90875',
            title='Assume a within-molecule mean of 0.12 and standard deviation of 0.60',
            caption='The actual denominator is the larger of the population standard deviation and 0.0001. It is computed over the complete response axis, including proteins outside the final ten.',
        ),
        sub(
            'Average the three variants',
            'Suppose the standardised margins from moleculeV, ladder and concert are 0.90875, 0.60 and 0.40. The fixed 50%, 25%, 25% mixture gives the following result.',
        ),
        mathbox('0.50 × 0.90875 + 0.25 × 0.60 + 0.25 × 0.40 = 0.704375'),
        note(
            'Read the sign in context',
            'A larger margin favours the model’s active interpretation relative to other proteins for that molecule. Zero marks the centre of the scale. No concentration cutoff applies. A missing value and a numerical zero have different meanings.',
        ),
        label='Stage 5   /   Worked score',
    )


def training():
    return page(
        7,
        'Why there are 36 response checkpoints',
        'The model name shift_odds refers to a fixed ensemble. Seed and epoch averaging happen before computing each variant’s mixed-endpoint margin.',
        'P20 · response/weights.json, response/__init__.py   /   Phase XX archive · GRADES.md, fit_grades20.py',
        table(
            [25, 15, 60],
            ['Variant', 'Weight', 'Training distinction'],
            [
                (
                    '`moleculeV`',
                    '0.50',
                    'Learns a shared set of view weights from the molecule, with retrieval, sign, quantitative and preference objectives.',
                ),
                ('`ladder`', '0.25', 'Adds graded within-source dose differences for target pairs and molecule pairs.'),
                ('`concert`', '0.25', 'Also learns per-output view allocations with a receptor-dependent interaction.'),
            ],
            nums=(1,),
        ),
        mathbox(
            '3 variants × 3 seeds × 4 snapshots = 36 checkpoints',
            'parameters per seed = 0.10 E₆ + 0.30 E₁₂ + 0.35 E₁₈ + 0.25 E₂₄',
            caption='Here each E denotes the predicted locations and scales from that epoch. Average these outputs over seeds 731921, 832367 and 901213. Apply the tail calculation and standardisation to each variant before taking the final mixture.',
        ),
        sub(
            'What a graded preference contributes',
            'Two observed concentrations for the same molecule can both be active and still differ substantially. The graded task compares an endpoint difference using a robust loss and trains a soft preference on the common response. Matching publication, assay type and endpoint helps reduce shared offsets without guaranteeing identical protocols.',
        ),
        sub(
            'Training and inference have different inputs',
            'Exact values and directionally censored records affect fitting. The study used AdamW, a one-cycle learning schedule with peak rate 0.00165 and gradient clipping at 4. Prediction uses saved parameters and molecular fingerprints. It needs no assay outcomes for the submitted query.',
        ),
        note(
            'A distinct research result',
            'The later `choice` and `paired` transfer heads remain separate experiments. Their retrospective scores cannot be attributed to the shift_odds field.',
        ),
        label='Stage 5   /   Training and deployment',
    )


def sheets():
    return [
        policy(),
        penalty(),
        slot(),
        risk_data(),
        experiments(),
        neural(),
        protein(),
        decoding(),
        mixing(),
        training(),
    ]
