"""Twelve-page meeting reference to accompany the full Manager Cat guide."""

from layout import (
    flow,
    note,
    page,
    sub,
    table,
)
from atlas import map_page
from recovery import brief
from production import comparison, established, example, operate, resolve
from start import axes


def reviewed():
    return page(
        1,
        'Full proteome and response',
        'Sparse protein evidence changes how candidates enter the list. The optional response scorer matches issued targets in either catalogue by exact accession.',
        'Guide Chapters 7 and 8   /   research/phase18/community/predict18.py, research/phase20/response/',
        flow(
            [
                ('20,429', 'Reviewed axis'),
                ('10 + 8', 'Dated panel'),
                ('Up to 24', 'Joint proposals'),
                ('10', 'Issued ranks'),
            ]
        ),
        table(
            [32, 68],
            ['Calculation', 'How it works'],
            [
                (
                    'Registry',
                    '20,429 human accessions and 20,351 distinct sequences. Three pooled 1,280-value ESM layers and sparse annotations support recipient representations.',
                ),
                (
                    'Through 2023',
                    'Five orders of ten describe the anchor and alternatives. Historical measurement support covers 1,593 positions.',
                ),
                (
                    '2024 refresh',
                    '214 registered positions. Add eight sign-blind challengers to ten historical offers. Rank using three tree heads over 27 features.',
                ),
                (
                    'Independent',
                    'Preserve unfamiliar seats during signed placement. Balanced uses the full 80-feature readout. Selective uses the earlier 58-feature readout.',
                ),
                (
                    'Joint Balanced',
                    'Three gated neural models, up to twelve peers and six new proposals. Keep the first five recovery ranks, then admit up to three twice-confirmed additions.',
                ),
                (
                    'Safeguards',
                    'Check applied order and overlap indicators. Some inputs retain the historical order, refreshed order or recovery. Numeric retrieval and ranking scores are unavailable here.',
                ),
            ],
            font=11.2,
        ),
        sub(
            'Optional response   /   separate from membership',
            'Three neural variants, three seeds and four snapshots per seed give 36 checkpoints over 2,607 protein positions. The scorer standardises an endpoint-based margin within a molecule. A missing accession or overlap can prevent annotation.',
        ),
        note(
            'Interpretation',
            'O76039 led the single-molecule example despite absent historical support. This demonstrates nomination. The interaction remains unverified. The response_margin field has no concentration unit.',
        ),
        label='Model inventory   /   Full proteome and response',
    )


def sheets():
    return [map_page(True), established(), axes(), resolve(), reviewed(), operate(), example(), comparison(), *brief()]
