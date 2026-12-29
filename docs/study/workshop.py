"""Executable route distinctions and worked neural calculations."""

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    INK,
    JADE,
    SAGE,
    SILVER,
    WHITE,
    B,
    R,
    arrow,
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


def route_map(c, w, h):
    """The historical encoder and receiver belong to a single separate workflow."""

    def block(x, y, b, title, detail, fill=FOG):
        rect(c, x, y, b, 44, fill)
        text(c, x + b / 2, y + 17.5, title, B, 12.5, FOREST, 'center', b - 12)
        text(c, x + b / 2, y + 33, detail, R, 11.3, INK, 'center', b - 12)

    block(0, 4, 239, 'Research interface', 'Operator chooses the installed models', CELADON)
    block(261, 4, 242, 'Historical acquisition', 'Separate offline study', CELADON)
    line(c, 24, 48, 24, 177, SAGE, 1.3)
    line(c, 285, 48, 285, 69, SAGE, 1.3)
    for yy, a, b in (
        (63, 'K   Guarded kernel', 'Established default'),
        (117, 'A   Agreement', 'Alternative established model'),
        (171, 'Reviewed coverage', 'A separate 20,429-protein route'),
    ):
        block(49, yy, 190, a, b)
        arrow(c, 24, yy + 6, 48, yy + 6, JADE)
    block(309, 63, 194, 'E   Molecular encoding', 'Raw query to historical features')
    arrow(c, 285, 69, 308, 69)
    line(c, 406, 107, 406, 170, SAGE, 1.5)
    rect(c, 336, 125, 140, 28, WHITE)
    text(c, 406, 143, 'Verified bridge', B, 11.6, GREY, 'center')
    arrow(c, 406, 155, 406, 170)
    block(309, 171, 194, 'H   Historical receiver', 'Historical evidence and decisions')
    line(c, 250, 0, 250, 216, SILVER, 0.8)


def routes():
    return page(
        1,
        'Trace the installed model before the score',
        'The same input can travel through different programs. Start by locating the model, then identify its protein universe, decision rule and evidence for accuracy.',
        'docs/research-release.md, agreement.md, historical-acquisition.md   /   Chapters 8, 9 and 12',
        figure(
            218,
            route_map,
            'K, A, E and H are reading aids on these pages. Only the documented command and request values belong in a real submission. The optional two-calibration average is another established installation.',
        ),
        table(
            [18, 39, 43],
            ['Step or route', 'What changes', 'What the researcher gets'],
            [
                (
                    'K',
                    'Five fingerprint views and a fitted molecular kernel drive the established ranking.',
                    'Ten established targets with numeric evidence fields. Add response estimates only where installed.',
                ),
                (
                    'A',
                    'Another model calibrates the same offers and can discount unreliable contacts.',
                    'The original target axis and input schema. A different score or ordering is possible.',
                ),
                (
                    'Reviewed',
                    'A larger registry and historical transfer rules nominate unfamiliar proteins.',
                    'Ranked accessions, coverage and overlap information. The established scores are unavailable.',
                ),
                (
                    'E',
                    'Historical molecular models prepare the query before the CPU receiver.',
                    'A protected intermediate representation and a receipt. The historical E reconstruction is a research control.',
                ),
                (
                    'H',
                    'The receiver turns that representation into an Independent or Joint Prediction.',
                    'Established, Balanced lists. This separate launcher has no response attachment or browser selector.',
                ),
            ],
            font=11.0,
            pad=4.7,
        ),
        note(
            'Two choices that belong to different people',
            'The operator chooses the installed model. The researcher chooses among supported request modes. Typing a new field into a request cannot change the installation.',
        ),
        label='Orientation   /   Five distinctions',
    )


def attention():
    return page(
        8,
        'Compute a masked message by hand',
        'One protein appears on two neighbouring lists. How much should each occurrence count? Relative attention and evidence strength enter the reviewed network through different calculations.',
        'P18 · community/net18.py · normalize, Joint.forward   /   Gated model, illustrative coordinates',
        table(
            [22, 16, 15, 18, 15, 14],
            ['Neighbour', 'Match', 'Similarity', 'Head logit', 'Gate logit', 'Value'],
            [
                ('First', 'Yes', '0.80', 'ln 3', 'ln 3', '2'),
                ('Second', 'Yes', '0.50', '0', '0', '5'),
                ('Third', 'No', '0.90', '9', '9', '100'),
            ],
            nums=(2, 3, 4, 5),
            caption='The value shown is the first coordinate of a 16-dimensional vector. We choose a deliberately large padded value to test the mask. The network normally has more neighbour positions.',
        ),
        sub(
            '1   Form a relative preference',
            'A high similarity does not help the third neighbour here. Its list lacks the requested protein. The implementation replaces that logit with a very negative number, applies softmax, masks the result and normalises again. Empty rows contribute zero.',
        ),
        mathbox(
            'exp(ln 3) = 3        exp(0) = 1        masked contribution = 0',
            'Attention weights = (0.75, 0.25, 0)',
            'First shared coordinate = 0.75 × 2 + 0.25 × 5 = 2.75',
            title='First of four attention distributions over neighbours',
        ),
        sub(
            '2   Let the evidence be weak in absolute terms',
            'The gate uses a sigmoid, which maps a raw logit to a value between zero and one. It then discounts each message by squared similarity. The denominator retains one unit of weight at zero.',
        ),
        mathbox(
            'First gate = 0.80² × 0.75 = 0.480',
            'Second gate = 0.50² × 0.50 = 0.125',
            'Pooled coordinate = (0.480 × 2 + 0.125 × 5) / 1.605',
            '                  = 1.585 / 1.605 ≈ 0.98754',
            title='Gated value from the very same offers',
        ),
        note(
            'What if both similarities fall by half?',
            'Holding the learned logits fixed leaves the relative attention unchanged. Each gate falls to a quarter of its previous size. The pooled coordinate becomes about 0.344. In a complete run the learned logits can also change.',
        ),
        label='Reviewed Joint Prediction   /   Worked example 1',
    )


def context_diagram(c, w, h):
    text(c, 0, 13, 'How the gated model assembles 32 numbers', B, 13, FOREST)
    start = 0
    for count, description, shade in (
        (4, 'Strength', JADE),
        (16, 'Gated values', FOREST),
        (4, 'Share', JADE),
        (4, 'Focus', FOREST),
        (4, 'Mass', JADE),
    ):
        width = w * count / 32
        rect(c, start, 25, width - 0.9, 42, shade)
        text(c, start + width / 2, 40, str(count), B, 12.1, WHITE, 'center')
        text(c, start + width / 2, 56, description, R, 11.2, WHITE, 'center', width - 6)
        start += width
    arrow(c, w / 2, 68, w / 2, 86, JADE)
    rect(c, 56, 87, w - 112, 27, CELADON)
    text(
        c, w / 2, 105, 'Learned projection to 48 coordinates + original slot state', B, 12.4, FOREST, 'center', w - 126
    )
    arrow(c, w / 2, 115, w / 2, 133, JADE)
    rect(c, 56, 134, w - 112, 27, FOG)
    text(
        c, w / 2, 152, 'Prepare the updated state for comparison with the other slots', R, 12.2, INK, 'center', w - 126
    )


def attention_context():
    return page(
        8,
        'Turn messages into a revised candidate',
        'A neighbour contributes information about one accession. The model still has to decide how that accession compares with all the other offers for the query.',
        'P18 · community/net18.py · Joint.forward   /   Shapes and example calculations',
        figure(
            164,
            context_diagram,
            'Each neighbour has a 16-wide value vector. Four attention heads handle separate groups of four coordinates. The gated variant keeps the first four shared coordinates and the full gated vector.',
        ),
        table(
            [24, 76],
            ['Quantity', 'Continue the example from the previous page'],
            [
                (
                    'Strength',
                    'The peak usable similarity is 0.80. The log of one plus the squared similarity sum is ln(1.89) = 0.6366. Two matches among four available neighbours give 0.50. The log of one plus the gate sum is ln(1.605) = 0.4731.',
                ),
                (
                    'Focus',
                    'For the first head, the sum of squared attention weights is 0.75² + 0.25² = 0.625. Concentrating the same weight on one neighbour would give 1.',
                ),
                (
                    'Mass',
                    'The first head’s expected squared similarity is 0.75 × 0.64 + 0.25 × 0.25 = 0.5425. Each of the other three heads contributes one focus and one mass value.',
                ),
            ],
            font=11.15,
        ),
        sub(
            'There is a second use of attention',
            'Now attend across valid candidate slots for this one molecule. Suppose a coordinate is 3 for slot one and 5 for slot two. Two separate weight vectors give two different summaries.',
        ),
        mathbox(
            'Summary 1 = 0.60 × 3 + 0.40 × 5 = 3.8',
            'Summary 2 = 0.25 × 3 + 0.75 × 5 = 4.5',
            'Slot two contributes (5, 5 − 3, 3.8, 4.5) at this coordinate.',
            title='One coordinate out of 48',
            caption='Each slot supplies its own 48-wide state, its difference from the first state and the two 48-wide summaries. The 192 inputs enter a residual network before the four prediction heads.',
        ),
        label='Reviewed Joint Prediction   /   Worked example 2',
    )


def training_loss():
    return page(
        10,
        'Compute one neural training loss',
        'A ligand has one measured active and one measured weak result in the valid slots of a simplified reviewed slate. Both outcomes inform the model. All other positions in this example are padding.',
        'P18 · community/net18.py · loss   /   Illustrative logits, exact objective',
        sub(
            'Start at zero evidence',
            'Set every raw output to zero. The sigmoid of zero is one half. A binary classifier incurs −ln(0.5) = ln 2 for either outcome. We will first count the eligible terms, then apply their training weights.',
        ),
        table(
            [25, 25, 25, 25],
            ['Head', 'Active slot', 'Weak slot', 'Weighted loss'],
            [
                ('Any record', 'Target 1', 'Target 1', '2.00 × ln 2'),
                ('Active', 'Target 1', 'Target 0', '2.00 × ln 2'),
                ('Active if recorded', 'Target 1', 'Target 0', '2.80 × ln 2'),
                ('Weak', 'Target 0', 'Target 1', '1.90 × ln 2'),
            ],
            nums=(3,),
            caption='The conditional loss has coefficient 1.40. The weak loss has coefficient 0.95. In this example both slots have a recorded sign, so each contributes to all four heads.',
        ),
        mathbox(
            'Binary terms = (2 + 2 + 2.8 + 1.9) ln 2 = 6.03038',
            'Each ranking logit = 0 + 0.45 ln(0.5)',
            'P(active slot under the ranking softmax) = 1 / 2',
            'Total loss = (8.7 + 1.75) ln 2 = 7.24339',
            title='Combine the binary and ranking terms',
            caption='Both ranking logits coincide. The single active slot contributes −ln(0.5). With one ligand and a unit correction, the weighted average leaves this value unchanged.',
        ),
        sub(
            'An unknown measurement is different from padding',
            'A third valid slot with an unknown sign contributes to record, active and weak detection, each with target zero. It cannot train the conditional sign head. It also competes in the ranking softmax. At zero logits the active now gets one third of the mass.',
        ),
        mathbox(
            'New loss = (8.7 + 2.95) ln 2 + 1.75 ln 3 ≈ 9.99774', title='Same logits, one additional valid competitor'
        ),
        note(
            'Why the number of active slots matters',
            'With two valid actives the ranking term averages their two log losses. The query weight also falls to about 0.758 of the one-active weight before normalising across the batch. This limits the influence of large profiles.',
        ),
        label='Training   /   Worked example',
    )
