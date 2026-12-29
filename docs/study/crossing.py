"""Intermediate measurements from two recorded runs of the public example library."""

from math import fsum

from example_trace import read
from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    SILVER,
    WHITE,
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

LEAD = 'Q9Y5N1'
SHIFT = 'Q15858'


def f(x, digits=6):
    return f'{x:.{digits}f}'.replace('-', '−')


def priority(ranks):
    return fsum(1 / rank for rank in ranks[:6]) + 9 * int(min(ranks[:6]) <= 12)


def nominates():
    u = read('kernel')
    a, b = [u.candidate[j] for j in (LEAD, SHIFT)]
    names = [
        'Protein',
        'Direct',
        'Consensus',
        'Panel',
        'Assigned list',
        'Reports list',
        'Presence list',
        'Report × sign',
        'Sign alone',
    ]
    return page(
        9,
        'Follow two proteins into the offer set',
        'Where does the future Joint leader first appear? Compare the nine channels measured on example-01 with the kernel. Each rank is one-based among 2,117 proteins.',
        'docs/release-walkthrough.json   /   P20 · native/tail_score20.py · aligned, probabilities, prepared',
        table(
            [26, 21, 15, 22, 16],
            ['View', 'Q9Y5N1 log', 'Rank', 'Q15858 log', 'Rank'],
            [(name, f(a.logs[i], 5), a.ranks[i], f(b.logs[i], 5), b.ranks[i]) for i, name in enumerate(names)],
            nums=(1, 2, 3, 4),
            font=11.5,
            pad=4.6,
            strong=(0,),
            caption='The first six ranks determine core nomination. The last three channels can affect subsequent scoring. The sign channel uses log sigmoid. Its exponent is not a share across targets.',
        ),
        mathbox(
            'Q9Y5N1   '
            + ('9 + ' if min(a.ranks[:6]) <= 12 else '')
            + ' + '.join(f'1/{r}' for r in a.ranks[:6])
            + ' = '
            + f(priority(a.ranks), 5),
            'Q15858    '
            + ('9 + ' if min(b.ranks[:6]) <= 12 else '')
            + ' + '.join(f'1/{r}' for r in b.ranks[:6])
            + ' = '
            + f(priority(b.ranks), 5),
            title='First 96 places   /   reciprocal ranks plus the lock bonus',
        ),
        sub(
            'A place is an opportunity',
            f'Q9Y5N1 is offer {a.position} and Q15858 is offer {b.position}, both in the 96-protein core. Q15858 ranks first on sign and twelfth on protein. That sign rank contributes no lock bonus. The later placement uses the wider set of features to score all 112 offers.',
        ),
        note(
            'Recover the retrieval field',
            'For Q15858, exp(−4.114622) ≈ 0.016332. This agrees with its retrieval score at the displayed precision. Nomination uses half-precision conditional margins, so the final digits need not match the separately normalised output.',
        ),
        label='Practical 3   /   Measured candidate channels',
    )


def two_rows(c, w, h, a, other):
    def panel(x, name, op):
        text(c, x + 119, 13, name, B, 12.8, FOREST, 'center')
        width, dy = 35, 24.1
        x0 = x + 28
        y0 = 39
        for j in range(6):
            text(c, x0 + width * (j + 0.5), 32, f'{j + 1:02}', B, 10.6, GREY, 'center')
            text(c, x + 10, y0 + dy * (j + 0.5) + 3.7, f'{j + 1:02}', B, 10.6, GREY, 'center')
        for i, row in enumerate(op):
            for j, value in enumerate(row):
                col = FOREST if value >= 0.5 else JADE if value >= 0.25 else CELADON if value >= 0.1 else FOG
                if i == j:
                    col = WHITE
                rect(c, x0 + j * width, y0 + dy * i, width - 1, dy - 1, col)
                label = '—' if i == j else f'{value:.3f}'.lstrip('0')
                text(
                    c,
                    x0 + width * (j + 0.5),
                    y0 + dy * (i + 0.5) + 3.3,
                    label,
                    B if value >= 0.25 else R,
                    11.2,
                    WHITE if value >= 0.25 else FOREST,
                    'center',
                )
        line(c, x0 - 1, y0, x0 - 1, y0 + dy * 6 - 1, SILVER)

    panel(0, 'First contacts A', a)
    panel(w - 238, 'Effective routes W', other)
    line(c, w / 2, 9, w / 2, h - 4, SILVER)


def detour():
    u = read('kernel')
    g = u.graph
    a, b = g.direct[0][1], g.direct[1][0]
    t = g.trust[1]
    net = g.final[0][1]
    return page(
        9,
        'Follow votes through six molecules',
        'The row is the molecule receiving evidence. The column is the molecule supplying it. A row sums to one before the recipient applies its own trust limit.',
        'docs/release-walkthrough.json   /   P20 · joint/two_step20.py · transition, route   /   study/example_trace.py',
        figure(
            187,
            lambda c, w, h: two_rows(c, w, h, g.direct, g.final),
            'The diagonal is forbidden. Darker cells carry more mass. A displayed .000 can be a tiny positive weight. Here every other molecule is already a direct contact, so a second step can redistribute weight only among those five speakers.',
        ),
        mathbox(
            f'Trust of 02 = {f(t)}     A(01,02) = {f(a)}     A(02,01) = {f(b)}',
            f'Attempted return = {f(a)} × {f(t)} × {f(b)} = {f(a * t * b)}',
            f'Keep on 02 = {f(a)} × (1 − {f(t)}) + {f(a * t * b)} = {f(g.retained[0][1])}',
            title='Prevent example-01 from endorsing itself through example-02',
            caption='The return is credited to the original speaker, 02. Treating it as new evidence for 01 would create a self-vote. Route weights use full precision before display.',
        ),
        sub(
            'Add the other paths that end at 02',
            f'The paths 01 → 03 → 02, 01 → 04 → 02, 01 → 05 → 02 and 01 → 06 → 02 together add {f(g.incoming[0][1])}. This gives W(01,02) = {f(g.retained[0][1])} + {f(g.incoming[0][1])} ≈ {f(net)}.',
        ),
        note(
            'Read the direction carefully',
            'Rows 01 and 02 consult different alternatives. The normalisation and trust are specific to the listener. Chemical similarity alone is symmetric, but the message weights need not be.',
        ),
        label='Practical 4   /   Measured transitions',
    )


def incoming():
    u = read('kernel')
    g = u.graph
    p = u.mass[SHIFT]
    parts, routed, total = g.trace(p)
    rho = u.reports[0]
    norm = fsum(v * v for v in rho)
    w = g.trust[0]
    strongest = max(range(1, 6), key=parts.__getitem__)
    return page(
        9,
        'Which neighbour supplied Q15858?',
        'Separate the weight a speaker receives from the molecular evidence it can supply. This calculation begins with the five report strengths for example-01 and ends with one Joint score.',
        'docs/release-walkthrough.json   /   P20 · joint/two_step20.py · advance, mix   /   study/example_trace.py',
        table(
            [12, 17, 17, 17, 18, 19],
            ['Speaker', 'Report r', 'Direct A', 'Final W', 'Mass p', 'W × p'],
            [(f'{j + 1:02}', f(rho[j]), f(g.direct[0][j]), f(g.final[0][j]), f(p[j]), f(parts[j])) for j in range(1, 6)]
            + [('Total', '', '1.000000', '1.000000', '', f(routed))],
            nums=(1, 2, 3, 4, 5),
            strong=(strongest - 1, 5),
            font=11.5,
            pad=4.6,
            caption='For example-01 and target Q15858 in the kernel model. W is the effective route from the previous page. Each p is the speaker’s own pre-vote molecular mass on this target.',
        ),
        mathbox(
            f'Sum of squared reports = {f(norm)}',
            f'A(01,02) = {f(rho[1])}² / {f(norm)} = {f(g.direct[0][1])}',
            f'Strongest term = {f(g.final[0][strongest])} × {f(p[strongest])} ≈ {f(parts[strongest])}',
            title='Normalise the contacts, then apply the effective routes',
        ),
        mathbox(
            f'Own term = {f(1 - w, 2)} × {f(p[0])} ≈ {f((1 - w) * p[0])}',
            f'Peer term = {f(w, 2)} × {f(routed)} ≈ {f(w * routed)}',
            f'Final ranking score = {f((1 - w) * p[0])} + {f(w * routed)} ≈ {f(total)}',
            title='Mix the message with the original molecular mass',
            caption=f'The strongest contribution comes from example-{strongest + 1:02}. It accounts for about {parts[strongest] * 100 / routed:.1f}% of the incoming Q15858 mass. This exceeds the 95% bound. The displayed arithmetic is rounded.',
        ),
        note(
            'An attribution for a fixed calculation',
            'Example-02 has the largest route weight, but 03 supplies far more Q15858 mass. Removing 03 could also change trust and routes among the remaining molecules. Simply subtracting its contribution cannot predict that experiment.',
        ),
        label='Practical 4   /   Measured contributions',
    )


def contrast():
    k, a = read('kernel'), read('agreement')
    p, q = k.mass[SHIFT], a.mass[SHIFT]

    def shares(g):
        t = g.trust[0]
        return [1 - t] + [t * weight for weight in g.final[0][1:]]

    x, y = shares(k.graph), shares(a.graph)

    def mix(a, b):
        return fsum(v * w for v, w in zip(a, b))

    kk, ka, ak, aa = mix(p, x), mix(p, y), mix(q, x), mix(q, y)
    mass = ((ak - kk) + (aa - ka)) / 2
    route = ((ka - kk) + (aa - ak)) / 2
    signed = lambda val: f'{val:+.7f}'.replace('-', '−')
    return page(
        9,
        'Separate new scores from new routes',
        'Q15858 leads both Joint rankings for example-01. The two fitted models change its mass and the weights used to share it. The six recorded rows explain the shift to the displayed precision.',
        'docs/release-walkthrough.json   /   src/aigis/release/experimental.py   /   study/crossing.py',
        table(
            [16, 21, 21, 21, 21],
            ['Row', 'K mass', 'A mass', 'K weight', 'A weight'],
            [(f'{i + 1:02}', f(p[i]), f(q[i]), f(x[i]), f(y[i])) for i in range(6)],
            nums=(1, 2, 3, 4),
            strong=(0,),
            font=11.3,
            pad=4.3,
            caption='K is the kernel and A is Agreement. Each weight column already includes trust. The first row is the recipient’s retained evidence. Multiply each mass by its weight and sum down all six rows.',
        ),
        table(
            [32, 34, 34],
            ['Choose the masses', 'Use kernel weights', 'Use Agreement weights'],
            [
                ('Kernel', f(kk, 7) + '   recorded', f(ka, 7) + '   calculated'),
                ('Agreement', f(ak, 7) + '   calculated', f(aa, 7) + '   recorded'),
            ],
            font=11.5,
            pad=5,
            caption='Only the diagonal cells are software outputs. The other two mix the recorded quantities to explain one score. Neither calculation is a selectable model.',
        ),
        mathbox(
            f'Mass = ½ × [({f(ak)} − {f(kk)}) + ({f(aa)} − {f(ka)})] ≈ {signed(mass)}',
            f'Route = ½ × [({f(ka)} − {f(kk)}) + ({f(aa)} − {f(ak)})] ≈ {signed(route)}',
            f'Combined shift ≈ {signed(aa - kk)}   using unrounded entries',
            title='Average the change over both orders of replacement',
        ),
        note(
            'Explain the movement without guessing the label',
            'About 92% of the shift in this score comes from molecular masses, including changes in what the peers send. The remainder comes from the routes. This accounts for one software result. It says nothing about measured activity or generalisation.',
        ),
        label='Operator comparison   /   Arithmetic attribution',
    )
