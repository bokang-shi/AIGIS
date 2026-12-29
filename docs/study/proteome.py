"""Reviewed branch. See the frozen Phase XVIII implementation and route selectors."""

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    WARM,
    WARN,
    WHITE,
    B,
    R,
    arrow,
    code,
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
from workshop import attention, attention_context


def axis_diagram(c, w, h):
    # This is a set diagram. Bands inside the accession axis are proportional.
    rect(c, 0, 19, w, 36, CELADON)
    q = w * 2629 / 20429
    rect(c, 0, 19, q, 36, JADE)
    text(c, 0, 11, 'REVIEWED HUMAN ACCESSIONS', B, 10, FOREST)
    text(c, w, 11, '20,429', B, 12, FOREST, 'right')
    text(c, q / 2, 41, '2,629', B, 12, WHITE, 'center')
    text(c, (q + w) / 2, 41, '17,800 outside the legacy axis', B, 13, FOREST, 'center')
    line(c, q / 2, 56, q / 2, 70, JADE)
    line(c, q / 2, 70, q / 2 + 16, 70, JADE)
    text(c, q / 2 + 22, 74, 'Shared accessions. The other eight legacy entries sit outside this axis.', R, 11.25, GREY)
    x = w * 1593 / 20429
    rect(c, 0, 112, w, 36, FOG)
    rect(c, 0, 112, x, 36, FOREST)
    text(c, 0, 104, 'DIRECT SUPPORT THROUGH 2023', B, 10, FOREST)
    text(c, w, 104, 'A second partition of the same 20,429', B, 11, FOREST, 'right')
    text(c, x / 2, 134, '1,593', B, 11, WHITE, 'center')
    text(c, (w + x) / 2, 134, '18,836 without this historical measurement support', B, 13, FOREST, 'center')


def catalogue():
    return page(
        8,
        'What does proteome-wide mean?',
        'A protein can have a catalogue row, a known sequence, a neighbouring family and no direct historical assay record. Ask which fact a coverage number measures.',
        'P18 · RESULTS.md, registry/recipient.py, registry/union_place/union_delivery18.py',
        figure(
            151,
            axis_diagram,
            'The bars count accessions. Each sorts by its own membership criterion. Their horizontal positions do not identify the same protein.',
        ),
        table(
            [26, 17, 57],
            ['Object', 'Count', 'Meaning'],
            [
                (
                    'Reviewed human',
                    '20,429',
                    'UniProt 2026_04 accession axis used by this build. A release snapshot, with future changes possible.',
                ),
                (
                    'Distinct sequences',
                    '20,351',
                    'Several accessions can share an amino-acid string. A sequence-level split must treat these as a group.',
                ),
                (
                    'Legacy universe',
                    '2,637',
                    '2,629 shared plus eight supplemental rows. Preserve the crosswalk and fitted order.',
                ),
                (
                    'Established route',
                    '2,117',
                    'Its own competition and benchmark mask. It has a different ranking procedure.',
                ),
                (
                    'Historical support',
                    '1,593',
                    'Reviewed positions with earlier measurements. A 1,353-member compatible subset also admits the historical supplementary scorer.',
                ),
                (
                    '2024 update',
                    '214',
                    'Distinct positions in the later registration bank. Its membership can overlap earlier support.',
                ),
            ],
            nums=(1,),
            font=11.65,
        ),
        note(
            'The important distinction',
            'A 20,429-way catalogue describes eligibility. A zero-shot claim requires successful prediction for proteins deprived of defined forms of prior evidence under a stated split, competing with the full alternative set.',
        ),
        label='Coverage   /   Axes and evidence',
    )


def route_map(c, w, h):
    def box(x, y, d, t, desc, col=FOG):
        rect(c, x, y, d, 47, col)
        text(c, x + 12, y + 18, t, B, 13, FOREST, limit=d - 23)
        text(c, x + 12, y + 35, desc, R, 11.15, GREY, limit=d - 23)

    box(0, 0, 304, 'Through 2023   /   Protected union', 'Five historical lists of ten, one anchor list', CELADON)
    box(331, 0, 172, '2024 overlap', 'Retain the historical ten', WARM)
    box(0, 74, 304, 'Through 2024   /   Refresh', 'Compare ten anchor positions and eight new offers')
    box(331, 74, 172, 'Earlier overlap', 'Retain refreshed ten', WARM)
    for y in (23, 97):
        arrow(c, 305, y, 330, y, WARN)
    arrow(c, 152, 47, 152, 73)
    arrow(c, 152, 121, 152, 147)
    box(
        0,
        148,
        w,
        'Signed historical comparison   /   Preserve unfamiliar positions',
        'Conditional response, active retrieval and weak retrieval among supported entries',
        CELADON,
    )
    for i, (title, desc, branch, detail) in enumerate(
        [
            ('Full signs', 'Moderate weak penalty', 'Independent', 'Balanced'),
            ('Earlier fit', 'Moderate weak penalty', 'Independent', 'Selective'),
            ('Recovery', 'Conditional score', 'Joint', 'Balanced, tail updates'),
        ]
    ):
        x = 174 * i
        arrow(c, x + 77, 195, x + 77, 222)
        box(x, 223, 155, title, desc)
        arrow(c, x + 77, 270, x + 77, 297)
        box(x, 298, 155, branch, detail, CELADON)
    text(
        c,
        w / 2,
        369,
        'Ten ordered accessions per issued query   /   optional response where permitted',
        B,
        12,
        FOREST,
        'center',
    )


def route():
    return page(
        8,
        'A second implementation of six stages',
        'Selecting reviewed coverage changes the evidence banks, nomination rules, placement model and library mechanism together. The final interface stays familiar.',
        'P20 · reviewed.py   /   P18 · community/predict18.py, residual/response_api18.py',
        figure(
            378,
            route_map,
            'Arrows to the right are safeguards for potentially repeated chemistry. They bypass downstream scoring and are reported separately from an invalid input.',
        ),
        columns(
            [
                sub(
                    'Stages 1 to 3',
                    'Resolve chemical identity. Assemble historical chemistry, prior orders and protein evidence. Propose a short list across the reviewed axis.',
                ),
            ],
            [
                sub(
                    'Stages 4 to 6',
                    'Refresh that shortlist. Apply the chosen signed policy or Joint tail. Report accessions, evidence flags and an optional separate response margin.',
                ),
            ],
        ),
        note(
            'Interpretation',
            'Reviewed output is rank-only. Missing numerical retrieval, molecular or ranking scores do not imply a score of zero. An established score cannot be copied across to explain a reviewed rank.',
        ),
        label='Route map   /   Entry and fallback',
    )


def transfer():
    return page(
        8,
        'How an unfamiliar protein enters the system',
        'A donor is a protein with usable learned information. A recipient is a protein to which we can relate that information. The registry keeps this distinction explicit.',
        'P18 · registry/recipient.py   /   src/aigis/phase17/protein/external_ranking.py',
        flow(
            [
                ('Sequence', 'Amino-acid string'),
                ('ESM-2', 'Three pooled layers'),
                ('Relations', 'Recipient × donor'),
                ('Transfer', 'Prior evidence'),
            ]
        ),
        sub(
            'Generate representations before inference',
            'The registry stores a 20,429 × 3 × 1,280 array of protein summaries. ESM-2 is a neural language model trained on protein sequences. Its hidden vectors reflect context along a sequence. The pooled layers here are 16, 24 and 33. The final 1,280-vector and donor relations serve different roles in the recipient adapter.',
        ),
        mathbox(
            'zᵢ = (eᵢ − centre) / max(‖eᵢ − centre‖, 10⁻⁸)',
            'ESM match = mean over three layers of zᵣ · zₐ',
            'Example   (0.84 + 0.62 + 0.73) / 3 = 0.73',
            title='One recipient r and donor a   /   illustrative cosines',
            caption='Centre each layer using its saved vector, then rescale to unit length. A dot product of unit vectors is cosine similarity.',
        ),
        table(
            [25, 75],
            ['Relation', 'What the registry can compare'],
            [
                ('Sequence', 'Similarity from a sparse sequence representation.'),
                (
                    'Family',
                    'Shared domain or family evidence. Pfam overlap with donor coverage also has a separate flag.',
                ),
                ('Function', 'Molecular-function terms provide an annotation-based relation.'),
                ('Pathway', 'Shared pathway membership connects proteins in the same process.'),
                (
                    'Physical',
                    'Direct recipient-to-donor columns in an interaction resource. These need not represent a ligand-binding site.',
                ),
            ],
            font=11.25,
        ),
        note(
            'Where this work occurs',
            'These are preparation and transfer resources. An ordinary request reuses fitted assets. It does not rerun ESM-2 on twenty thousand sequences. A relation in the registry is also insufficient evidence that it helped a final rank.',
        ),
        label='Representation   /   Recipient to donor',
    )


def union():
    return page(
        8,
        'How the historical ten are assembled',
        'The historical parent combines evidence for directly supported proteins with a queue of unfamiliar candidates. The result is the anchor for the annual update.',
        'P18 · registry/union_place/union_delivery18.py, renewal/live18.py, engine/ensemble_service18.py',
        sub(
            '1   Align historical orders',
            'The parent exposes ordered proposals from several estimates. Its chemistry interface includes a 384-wide query representation, 64 reference indices and a 64 × 25 reference feature table per eligible query. The direct union consolidates refined, stricter and supplementary orders. It compares compatible positions after projecting onto the same support mask.',
        ),
        mathbox(
            'v(r) = 1.7 / (r + 0.7) when present, otherwise 0',
            'U = 0.49 v(refined) + 0.10 v(strict) + 0.41 v(supplement)',
            'Ranks 2, absent, 1 give 0.49 × 0.6296 + 0 + 0.41 = 0.7185',
            title='A worked vote   /   illustrative ranks',
            caption='The first compatible refined identity has priority 3, above the maximum ordinary vote of 1. Unavailable positions keep their identity in this merge.',
        ),
        sub(
            '2   Compete for positions',
            'The union assigns two decreasing sequences of log scores. Direct evidence depends on rank agreement, historical response and confidence. The unfamiliar queue starts with a depth penalty and adds corroboration from other orders, temporal evidence and a rarity prior. A price term changes the relative opportunity cost. The ten highest combined bids decide how many positions each side gets.',
        ),
        sub(
            '3   Pass five views to the next step',
            'Keep the protected balanced union, a supported-only order, an unfamiliar-only order and two alternative mixed orders. The tensor has five lists of ten. Targets may recur across lists. Position, cross-list agreement and the number of supported entries all become evidence.',
        ),
        note(
            'Why preserve alternatives?',
            'A target can be consistently second across several proposals and still lose a single contest. The next model can use that agreement. The five lists are historical rankings, distinct from the five molecular fingerprints.',
        ),
        label='Historical parent   /   Independent nomination',
    )


def dated():
    return page(
        8,
        'Eight challengers from the update year',
        'If the query passes the 2024 overlap screen, the update supplies alternatives. Nomination uses measured chemistry without inspecting the sign of the measurement.',
        'P18 · renewal/kernel18.py, renewal/portable18.py, renewal/decision18.py',
        flow(
            [
                ('Ten held places', 'Protected union'),
                ('214 positions', '2024 evidence'),
                ('Eight additions', 'Exclude repeats'),
                ('Panel of 18', 'Ten plus eight'),
            ]
        ),
        sub(
            'Convert many measurements into eleven fields',
            'Compute a weighted similarity s for each dated reference. Keep the maximum s overall, against active examples and against weak examples. Also retain the best primary fingerprint and best single view. Complete the row with three masses and three log counts, for all, active and weak support. An ambiguous record can inform exposure.',
        ),
        mathbox(
            's = 0.36 T₁ + 0.18 T₂ + 0.18 T₃ + 0.14 T₄ + 0.14 T₅',
            'mass = ln(1 + Σ exp[24(s − 0.45)] / (n + 1)⁰·³⁵)',
            's = 0.46 and 0.53 give 1.2712 and 6.8210 before scaling',
            'ln(1 + (1.2712 + 6.8210) / 3⁰·³⁵) = 1.8732',
            title='Two historical neighbours   /   illustrative',
            caption='T is a Tanimoto similarity. Each mass has its own comparison set and size n. Exponentiation favours closer neighbours. The denominator moderates support volume.',
        ),
        sub(
            'Choose challengers by exposure',
            'A target whose best blend is 0.53, best primary is 0.56 and peak view is 0.70 gets approximately 0.74 × 0.53 + 0.16 × 0.56 + 0.10 × 0.70 = 0.5518. Exclude the existing ten and keep the eight highest priorities.',
        ),
        note(
            'Reproducibility detail',
            'The implementation rounds the eleven fields to multiples of 1/4,096 before selection and again to 1/2,048 for the refresh model. The arithmetic above omits these small steps.',
        ),
        label='Annual update   /   Challenger nomination',
    )


def refresh():
    return page(
        8,
        'Which offers survive the update?',
        'The update estimates how likely a record is and how likely it is to be active. These are different questions in a selectively measured database.',
        'P18 · renewal/decision18.py, renewal/portable18.py, renewal/shield18.py',
        table(
            [23, 77],
            ['Input group', 'Features per offer'],
            [
                (
                    '11 historical',
                    'Five rank positions, support flag, agreement count with its margin and maximum, number of first places and count of supported anchor slots.',
                ),
                (
                    '16 exposure',
                    'Best blend and primary values with margins and maxima, peak, breadth, disagreement, log support, overall mass and adjusted mass with margins and maxima.',
                ),
                (
                    '27 in all',
                    'The absence variant omits the explicitly positive and weak proximity fields. Its supervised targets still include measured outcomes.',
                ),
            ],
        ),
        sub(
            'Three outputs from three fitted seeds each',
            'Let r estimate the chance of a recorded label, c estimate active conditional on a record and a estimate an active return directly. Each head averages three gradient-boosted tree predictions. Blend the direct and factorised estimates before applying the position prior.',
        ),
        mathbox(
            'A = (a + r c) / 2                  score = ln A − 0.31 ln b',
            'Anchor 2    a = 0.30, r = 0.60, c = 0.65   →   A = 0.345',
            'New offer   a = 0.56, r = 0.60, c = 0.90   →   A = 0.550',
            'Compare     0.345 × 2⁻⁰·³¹ = 0.2783   vs   0.550 × 14⁻⁰·³¹ = 0.2427',
            title='Illustrative competition   /   b is 1 to 10 for anchors and 14 for every challenger',
            caption='Exponentiation preserves ordering. The challenger has the larger A and still trails after the position discount. The ten highest scores form a provisional order.',
        ),
        note(
            'A safeguard for the leading unfamiliar target',
            'When the old leader lacks historical support and the new leader has no registration in the update year, restore the old leader and weave in the remaining offers without duplicates.',
        ),
        label='Annual update   /   Refresh decision',
    )


def signed():
    return page(
        8,
        'Recover the sign of historical evidence',
        'The next calculation asks whether the nearest historical chemistry is encouraging or discouraging for a particular target. Its answer can affect retrieval directly.',
        'P18 · residual/response_api18.py, residual/sign18.py, residual/admit18.py',
        sub(
            'A local response estimate',
            'Both historical time windows have packed fingerprints and precomputed coefficients per reference. The readout records summary statistics, maximum similarity, a concentrated support mass and three weighted sums. One sum captures a fitted response contribution and another reflects within-study information.',
        ),
        mathbox(
            'k(s) = 0.5 s + 0.25 s² + 0.25 s⁴',
            'k(0.60) = 0.4224                k(0.20) = 0.1104',
            'With coefficients 0.7 and −0.3, the weighted sum is',
            '0.7 × 0.4224 − 0.3 × 0.1104 = 0.26256',
            title='One column of the readout   /   illustrative fitted coefficients',
            caption='The signed contribution depends on learned coefficients. The nearest neighbour alone does not determine it. Each time window is handled separately.',
        ),
        table(
            [24, 17, 59],
            ['Model', 'Fields', 'What the trees see'],
            [
                (
                    'Earlier fit',
                    '58',
                    '27 refresh inputs, nine summaries from each bank, 13 additional signed features from the earlier bank.',
                ),
                (
                    'Full fit',
                    '80',
                    'Also 13 signed features from the recent bank and nine cross-window trend and agreement fields.',
                ),
            ],
            nums=(1,),
        ),
        sub(
            'A second family of tree heads',
            'Each model predicts conditional response c, active retrieval a and weak retrieval w. The reference pack averages three seeds for each head. Keep r from refresh. Models fitted on different evidence can disagree even for an identical target panel.',
        ),
        note(
            'Two meanings of response',
            'Here the signed estimates are internal ranking features. The separate optional output in Chapter 7 is attached to the delivered target by accession and leaves the list unchanged.',
        ),
        label='Signed readout   /   Earlier and full evidence',
    )


def replace():
    return page(
        8,
        'How a weak penalty changes admission',
        'The signed decision reuses the panel of 18. Its seat mask fixes every unfamiliar position in the refreshed order, then fills the remaining places with historically supported candidates.',
        'P18 · residual/admit18.py, residual/response_api18.py',
        mathbox(
            'A = (a + r c) / 2                       W = [w + r(1 − c)] / 2',
            'Moderate score = A × b⁻⁰·³¹ − 0.40 W',
            'Recovery score = A × b⁻⁰·³¹ × (c + 0.05)',
            title='Two objectives on the same panel',
            caption='A and W estimate a measured active or weak return. The exponent uses original panel slots. The fitted c, a and w here come from the signed heads.',
        ),
        table(
            [35, 31, 34],
            ['Illustrative values', 'Supported anchor', 'Supported challenger'],
            [
                ('Position prior b', '2', '14'),
                ('r, c, a, w', '0.60, 0.65, 0.30, 0.18', '0.60, 0.90, 0.56, 0.07'),
                ('A and W', '0.345 and 0.195', '0.550 and 0.065'),
                ('Discounted active', '0.2783', '0.2427'),
                ('Less 0.40 W', '0.2783 − 0.0780', '0.2427 − 0.0260'),
                ('Moderate score', '0.2003', '0.2167'),
            ],
            nums=(1, 2),
        ),
        para(
            'A lower weak estimate reverses the order. If there is one supported place left and these are the best remaining two offers, the challenger receives it. A fixed unfamiliar target at rank four would remain fourth throughout this step.'
        ),
        sub(
            'How objectives use the estimates',
            'Reviewed Independent Balanced uses the full fit with the moderate penalty. Independent Selective applies the same penalty using the earlier fit. Joint Balanced starts from the earlier conditional recovery score. Recovery is an internal reference, outside the core user choices.',
        ),
        note(
            'A useful implementation test',
            'After each signed admission the output mask of historical support must equal the input mask, all fixed positions must match, and the ten accessions must be distinct. The later Joint tail has a different rule.',
        ),
        label='Signed readout   /   Admission example',
    )


def graph():
    return page(
        8,
        'How a reviewed library shares evidence',
        'The reviewed Joint route builds a chemical graph over a submitted library. Each query can receive information both about its existing panel and about proteins absent from it.',
        'P18 · community/portable_graph18.py, community/net18.py',
        flow(
            [
                ('Identity groups', 'One representative'),
                ('Peers', 'At most 12'),
                ('Own offers', '18 per query'),
                ('Additional', 'At most 6'),
            ]
        ),
        sub(
            '1   Choose distinct peers',
            'Resolve chemical aliases and discard the query’s own group. Order the other representatives by 0.42 times primary similarity plus 0.58 times the five-view blend. Retain up to twelve. A usable edge also requires primary similarity strictly above 0.33. Independent Prediction never builds this graph.',
        ),
        sub(
            '2   Collect targets proposed by peers',
            'Each peer supplies its 18 offers. Slot weights decline from 1.00 to 0.06 for the historical ten, then restart at 0.65 and decline to 0.08 for the dated eight. This gives a new dated challenger a larger initial vote than many low-ranked historical proposals.',
        ),
        mathbox(
            'e = 0.65 × primary + 0.35 × blend',
            'integer credit = round(65,536 × e² × slot weight)',
            'For 0.55 and 0.51,   e = 0.536',
            'Slot 11 contributes round(65,536 × 0.536² × 0.65) = 12,238',
            title='Illustrative credit from a qualifying peer',
            caption='Integer arithmetic after rounding keeps the accumulated votes stable under a change of summation order. A later confirmation vote has a different definition.',
        ),
        sub(
            '3   Construct a panel of at most 24',
            'Sum credit by accession. Remove the query’s own 18 offers and select the six largest positive totals. Resolve exact ties by the smaller catalogue index. An unfilled slot is masked. For every candidate record which neighbour proposed it, where and at what similarity.',
        ),
        label='Reviewed Joint Prediction   /   Graph construction',
    )


def network_diagram(c, w, h):
    def block(x, y, b, t, d, fill=FOG):
        rect(c, x, y, b, 46, fill)
        text(c, x + b / 2, y + 18, t, B, 12.7, FOREST, 'center', b - 10)
        text(c, x + b / 2, y + 35, d, R, 10.95, GREY, 'center', b - 10)

    block(0, 0, 218, '18 local offers × 63 fields', 'Project each offer to 48 features', CELADON)
    block(243, 0, 260, 'Matching neighbour offers', 'Same projection, gathered by accession')
    block(0, 72, 218, 'Up to 24 query vectors', 'Add extra slots and two coverage flags')
    block(243, 72, 260, 'Pairwise comparison', '12 query, 12 key, 12 products and 4 edge')
    block(243, 144, 260, 'Four attention weights and one gate', 'Combine weighted 16-wide values and context')
    block(0, 144, 218, 'Residual update', 'Add projected context to query state')
    block(0, 216, 218, 'Two pooled summaries', 'Compare each slot with the first slot')
    block(243, 216, 260, 'Four predictions per slot', 'Record, active, conditional and weak', CELADON)
    for x in (109, 373):
        for y in (46, 118):
            arrow(c, x, y, x, y + 25)
    arrow(c, 219, 95, 242, 95)
    arrow(c, 242, 167, 219, 167)
    arrow(c, 109, 190, 109, 215)
    arrow(c, 219, 239, 242, 239)


def network():
    return page(
        8,
        'Inside the reviewed graph network',
        'The neural network compares each candidate with matching proposals on neighbouring molecules. It then compares candidates within the query.',
        'P18 · community/net18.py, Joint.forward, community/portable_graph18.py',
        figure(
            264,
            network_diagram,
            'One of three gated networks. An extra slot starts with a learned vector. A target identifier joins matching offers and never serves as a numerical predictor.',
        ),
        para(
            'The 63 input fields comprise 15 historical rank indicators, two flags, eleven refresh values and seven contrasts, plus fourteen terms from each dated bank. The first linear layer maps 63 fields to 48. Layer normalisation and a smooth SiLU nonlinearity precede a second 48-wide map.'
        ),
        mathbox(
            'gateᵢ = similarityᵢ² × sigmoid(gᵢ)',
            'pooled value = Σ gateᵢ valueᵢ / (1 + Σ gateᵢ)',
            title='One path through the network   /   only matching neighbours contribute',
            caption='The added 1 shrinks a weak or isolated signal. A parallel attention path allocates relative importance among neighbours.',
        ),
        para(
            'The network combines the pooled value, attention summaries and support strength. After adding this context, two attention-weighted summaries over valid slots describe the competition. A final network reads each state, its difference from slot one and both summaries. Average the four sigmoid outputs across the three fits.'
        ),
        label='Reviewed Joint Prediction   /   Neural scoring',
    )


def tail():
    return page(
        8,
        'How two peers can change rank six',
        'A high graph score only earns a proposal. The release then requires independent corroboration inside the submitted library before changing the tail.',
        'P18 · community/decide18.py, community/fusion18.py, community/predict18.py',
        sub(
            'Score all eligible offers',
            'For each network prediction compute the conditional recovery score (A × b⁻⁰·³¹) × (c + 0.05). Combine its result with the direct estimate for the original 18 slots. The six new candidates only have network scores.',
        ),
        mathbox(
            'Inside the original panel    s = network⁰·⁶⁵ × direct⁰·³⁵',
            'Example    0.24⁰·⁶⁵ × 0.18⁰·³⁵ = 0.2170',
            title='Geometric pooling   /   illustrative values',
            caption='The code floors each input at 10⁻¹⁰ in this step. It selects the ten highest scores from valid positions before testing confirmation.',
        ),
        table(
            [23, 29, 48],
            ['Offer', 'Peer evidence', 'Tail decision'],
            [
                ('X', 'Slots 2 and 11', 'Two qualifying votes. X is missing from the recovery ten. Admit it.'),
                ('Y', 'Slots 4 and 11', 'Only slot 11 counts. One vote cannot add Y.'),
                (
                    'C',
                    'Slots 1, 3 and 12',
                    'Three qualifying votes. C already appears in recovery and retains third place.',
                ),
            ],
        ),
        code(
            'Recovery     A B C D E   F G H I J',
            'Tail         A B C D E   X F G H I',
            title='Illustrative list   /   X, Y and C appear in the proposal list',
            caption='Only one offer qualifies here. The five leading recovery positions stay fixed, the old tail shifts right and J drops out.',
        ),
        note(
            'The exact rule',
            'A qualifying group can cast one vote per target from slots 1, 2, 3, 11 or 12. Insert up to three missing, twice-confirmed offers in proposal order. With no usable links, retain recovery. The first five are protected against this internal reference.',
        ),
        label='Reviewed Joint Prediction   /   Tail policy',
    )


def safeguards():
    return page(
        8,
        'Read the route that actually ran',
        'A request can succeed and still take a fallback. The route field and overlap indicators are part of the scientific evidence.',
        'P18 · community/predict18.py, renewal/portable18.py, residual/response_api18.py   /   P20 · backends.py',
        table(
            [29, 31, 40],
            ['Condition', 'Applied order', 'Implication'],
            [
                (
                    '2024 identity screen fires',
                    'Historical protected union',
                    'The refresh would risk reusing the submitted chemistry. Its later decisions are bypassed.',
                ),
                (
                    'Earlier fingerprint match after refresh',
                    'Updated challenger',
                    'Keep the refresh. Suppress the internal signed change. Inspect the overlap alert.',
                ),
                (
                    'Joint without an eligible peer',
                    'Recovery',
                    'The graph tail has no admissible evidence. An Independent Balanced request could give a different answer.',
                ),
                ('Eligible Independent', 'Balanced or Selective', 'The signed readout decides supported positions.'),
                ('Eligible Joint', 'Tail', 'The graph may leave all positions unchanged if no new offer qualifies.'),
            ],
        ),
        sub(
            'How overlap is tested',
            'The 2024 screen checks parent or neutral keys against stored aliases and exact equality of any corresponding nonempty packed fingerprint. The earlier screen checks nonempty historical fingerprint matches. Equality of a bit vector can arise from a collision. Treat the flag as a conservative warning.',
        ),
        sub(
            'What the output does and does not establish',
            'Direct historical support describes the protein. An overlap alert describes the query. A separate response value can also be unavailable for lack of accession coverage. None of these flags tells us whether the specific predicted pair has been confirmed.',
        ),
        note(
            'Question for a supervisor meeting',
            'If a hit is described as zero-shot, ask about the date of its support mask, overlap with newer observations, sequence duplicates, family proximity and the evaluation competitor set. Chapter 11 shows what changes when those questions are answered.',
        ),
        label='Reviewed coverage   /   Interpretation',
    )


def sheets():
    return [
        catalogue(),
        route(),
        transfer(),
        registry(),
        union(),
        dated(),
        refresh(),
        signed(),
        replace(),
        graph(),
        network(),
        attention(),
        attention_context(),
        tail(),
        safeguards(),
    ]


def registry():
    return page(
        8,
        'What gives a protein its neighbours?',
        'A shared annotation can connect two proteins. A rare shared annotation should usually contribute more than a ubiquitous one. The transfer registry makes that intuition explicit.',
        'P18 · registry/transfer.py · encode4, mat_from_bags, membership, direct   /   registry/recipient.py',
        table(
            [22, 35, 43],
            ['Channel', 'Underlying record', 'Feature construction'],
            [
                (
                    'Sequence',
                    'Amino-acid string from the aligned protein record.',
                    'Use the distinct words of length four. The base-26 encoding has 456,976 possible columns.',
                ),
                (
                    'Family',
                    'InterPro and Pfam identifiers.',
                    'Use present domains and families. A separate mask indicates overlap with a donor Pfam.',
                ),
                (
                    'Function',
                    'Gene Ontology molecular-function terms.',
                    'Exclude explicitly negated annotations. An absent annotation can represent a gap in knowledge.',
                ),
                (
                    'Pathway',
                    'Reactome human membership at all represented levels.',
                    'A shared process gives functional context. Broad processes are less specific.',
                ),
                (
                    'Physical',
                    'STRING physical interaction links.',
                    'Keep mapped non-self weights at least 0.4. This uses a direct link to each donor.',
                ),
            ],
            font=11.15,
            pad=4.4,
        ),
        mathbox(
            'w(d) = 1 + ln[20,663 / (1 + d)]',
            'd = 99, 999, 4,999    →    w = 6.3309, 4.0283, 2.4189',
            title='Sequence and membership channels   /   illustrative frequencies',
            caption='d counts reference proteins carrying a feature. The numerator uses 20,662 historical reference rows plus one. That reference size sets weights. It is separate from the number of proteins competing for a rank.',
        ),
        sub(
            'Two normalised rows',
            'Let P have the first two features and Q the first and third. Their lengths are 7.5039 and 6.7773. After division, P = (0.84369, 0.53683, 0) and Q = (0.93414, 0, 0.35691). Only the rare first column contributes to their dot product, about 0.78812. Their unweighted cosine would be 0.50.',
        ),
        note(
            'Separate preparation from evidence of benefit',
            'The adapter can supply these relations and ESM context. The earlier five-channel established model uses its own subset. Current knowledge can enter historical annotations, so a date-filtered assay split alone cannot establish a strict historical prediction.',
        ),
        label='Representation   /   External resources',
    )
