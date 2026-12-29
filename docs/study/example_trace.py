"""Scalar audit of the six-distinct-molecule demonstration.
All inputs are unlabelled. A directed contact is report strength at [listener, speaker].
The numerical implementation below uses no trained software or scientific packages.
"""

import hashlib
import json
from dataclasses import dataclass
from math import exp, fsum, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def close(observed, expected, label, tol=1.5e-7):
    if not isclose(observed, expected, rel_tol=0, abs_tol=tol):
        raise ValueError(f'{label}: got {observed!r}, expected {expected!r}')


@dataclass
class Listening:
    direct: list
    trust: list
    retained: list
    incoming: list
    final: list

    def trace(self, mass, viewer=0):
        if len(mass) != len(self.trust) or not all(0 <= x <= 1 for x in mass):
            raise ValueError('Invalid example molecular mass')
        contributions = [a * p for a, p in zip(self.final[viewer], mass)]
        shared = fsum(contributions)
        trust = self.trust[viewer]
        return contributions, shared, (1 - trust) * mass[viewer] + trust * shared


def listening(reports):
    ix = range(6)
    if len(reports) != 6 or any(len(row) != 6 for row in reports):
        raise ValueError('Expected six directed report rows of length six')
    if any(not 0 <= x <= 1 for row in reports for x in row):
        raise ValueError('Invalid report weight')
    if any(row[j] != 0 for j, row in enumerate(reports)):
        raise ValueError('Diagonal self-report weight')
    trust = [min(0.85, max(row)) for row in reports]
    totals = [fsum(x * x for x in row) for row in reports]
    if min(totals) <= 1e-20:
        raise ValueError('Expected at least one active route per example')
    direct = [[x * x / s for x in row] for s, row in zip(totals, reports)]
    retained = [[direct[i][j] * (1 - trust[j] + trust[j] * direct[j][i]) for j in ix] for i in ix]
    incoming = [[fsum(direct[i][k] * trust[k] * direct[k][j] for k in ix) if i != j else 0.0 for j in ix] for i in ix]
    final = [[retained[i][j] + incoming[i][j] for j in ix] for i in ix]
    for routes in [direct, final]:
        for i, row in enumerate(routes):
            close(fsum(row), 1.0, 'total row mass', 1e-11)
            close(row[i], 0.0, 'self path', 1e-11)
    return Listening(direct, trust, retained, incoming, final)


@dataclass
class Candidate:
    logs: list
    ranks: list
    position: int
    raw: float
    molecular_rank: int | None

    def __post_init__(self):
        if len(self.logs) != 9 or len(self.ranks) != 9:
            raise ValueError('Expected nine scores for nomination')
        if not all(1 <= r <= 2117 for r in self.ranks):
            raise ValueError('Channel rank is outside its axis')
        if not 1 <= self.position <= 112 or (self.molecular_rank is not None and not 1 <= self.molecular_rank <= 10):
            raise ValueError('Offer position or molecular rank out of range')
        if min(self.ranks[:6]) <= 12 and self.position > 96:
            raise ValueError('A locked offer is missing from the core')


@dataclass
class Example:
    candidate: dict
    reports: list
    graph: Listening
    mass: dict
    denominator: float


def verify_public(example, folder):
    path = ROOT / 'examples/research' / folder / 'library/predictions.json'
    issued = json.loads(path.read_bytes())['results']
    if [row['query_id'] for row in issued] != [f'example-{i:02}' for i in range(1, 7)]:
        raise ValueError(f'{folder} input order')
    for i, row in enumerate(issued):
        close(example.graph.trust[i], row['evidence']['peer_weight'], 'peer trust')
    single = json.loads((path.parents[1] / 'single/predictions.json').read_bytes())['results'][0]
    for target in single['targets']:
        acc = target['accession']
        if target['rank'] != example.candidate[acc].molecular_rank:
            raise ValueError(f'{acc} Independent order')
        close(target['molecular_score'], example.mass[acc][0], f'{acc} Independent mass')
    joint = {t['accession']: t for t in issued[0]['targets']}
    for acc in example.mass:
        candidate = example.candidate.get(acc)
        if acc in joint and joint[acc]['evidence']['kernel_offer'] != (candidate is not None):
            raise ValueError(f'{acc} offer status')
        mass = example.mass[acc]
        p = 0 if candidate is None else 1 / (1 + exp(-candidate.raw)) / example.denominator
        close(p, mass[0], f'{acc} calibrated mass')
        for i, row in enumerate(issued):
            status = next((x for x in row['targets'] if x['accession'] == acc), None)
            if status:
                close(mass[i], status['molecular_score'], f'{acc} speaker {i + 1}')
                close(example.graph.trace(mass, i)[-1], status['ranking_score'], f'{acc} ranking {i + 1}')
            else:
                rank10 = row['targets'][-1]['ranking_score']
                if example.graph.trace(mass, i)[-1] > rank10 + 1.5e-7:
                    raise ValueError(f'{acc} exceeds public cut-off for {i + 1}')


def verify_contacts(reports, trust, direct, effective):
    layers = listening(reports)
    for i in range(6):
        close(layers.trust[i], trust[i], 'recorded trust')
        for j in range(6):
            close(layers.direct[i][j], direct[i][j], 'one-step operator')
            close(layers.final[i][j], effective[i][j], 'two-step operator')
    return layers


CHANNELS = ('protein', 'direct', 'consensus', 'panel', 'assigned', 'reports', 'presence', 'response', 'purity')


def parse(record):
    names = [f'example-{i:02}' for i in range(1, 7)]
    if record['query_ids'] != names or record['query_id'] != names[0]:
        raise ValueError('Expected ordered example-01 through example-06')
    reports = []
    for i, (ids, scores) in enumerate(zip(record['contact_ids'], record['contact_reports'], strict=True)):
        row = [0.0] * 6
        speakers = set()
        for index, value in zip(ids, scores, strict=True):
            if index is None and value is None:
                continue
            if index not in range(1, 7) or index in speakers or index == i + 1:
                raise ValueError('Unexpected speaker')
            row[index - 1] = value
            speakers.add(index)
        if len(speakers) != 5:
            raise ValueError('Expected every other peer in the example')
        reports.append(row)
    graph = verify_contacts(reports, record['trust'], record['front'], record['transport'])
    returned = fsum(graph.direct[0][j] * graph.trust[j] * graph.direct[j][0] for j in range(6))
    close(returned, record['returned'], 'measured withheld self weight')
    for contact in record['contacts']:
        j = names.index(contact['query_id'])
        close(contact['report'], reports[0][j], 'directed contact')
        close(contact['direct_weight'], graph.direct[0][j], 'contact weight')
        close(contact['effective_weight'], graph.final[0][j], 'effective weight')
    selected = {}
    masses = {}
    for code, item in record['targets'].items():
        channels = item['channels']
        if set(channels) != set(CHANNELS):
            raise ValueError('Unexpected carrier channel')
        if item['offer_position'] is not None:
            selected[code] = Candidate(
                logs=[channels[k]['log_value'] for k in CHANNELS],
                ranks=[channels[k]['rank'] for k in CHANNELS],
                position=item['offer_position'],
                raw=item['margin'],
                molecular_rank=item['independent_rank'],
            )
            if item['core'] != (item['offer_position'] <= 96):
                raise ValueError('Core status')
        else:
            close(item['molecular_score'], 0.0, 'unoffered mass')
        mass = item['peer_masses']
        masses[code] = mass
        close(mass[0], item['molecular_score'], 'own molecular mass')
        _, incoming, score = graph.trace(mass)
        close(incoming, item['message'], 'two-step message')
        close(score, item['ranking_score'], 'ranking score')
    return Example(selected, reports, graph, masses, record['denominator'])


def read(model):
    return parse(json.loads((ROOT / 'docs/release-walkthrough.json').read_bytes())[model])


def audit():
    provenance = json.loads((ROOT / 'docs/release-walkthrough.json').read_bytes())['provenance']
    if (provenance['catalogue'], provenance['core_width'], provenance['offer_width'], provenance['role']) != (
        2117,
        96,
        112,
        'mean',
    ):
        raise ValueError('Unexpected example model')
    for model, folder in [('kernel', 'outputs'), ('agreement', 'agreement')]:
        for mode in ('single', 'library'):
            result = ROOT / 'examples/research' / folder / mode / 'predictions.json'
            if hashlib.sha256(result.read_bytes()).hexdigest() != provenance[f'{model}_{mode}_sha256']:
                raise ValueError(f'{model} {mode} does not match the trace')
    k = read('kernel')
    a = read('agreement')
    verify_public(k, 'outputs')
    verify_public(a, 'agreement')
    for acc in set(k.candidate) & set(a.candidate):
        x, y = k.candidate[acc], a.candidate[acc]
        if (x.ranks, x.logs, x.position) != (y.ranks, y.logs, y.position):
            raise ValueError(f'{acc} core changed')
    close(k.denominator, 0.2339869834, 'measured placement denominator', 1.0e-10)
    if k.candidate['Q9Y5N1'].position != 1 or k.candidate['Q15858'].position != 8:
        raise ValueError('Unexpected offer positions')
    if k.candidate['Q15858'].ranks[-1] != 1 or k.candidate['Q15858'].ranks[0] != 12:
        raise ValueError('Unexpected Q15858 evidence channels')
    parts, shared, kk = k.graph.trace(k.mass['Q15858'])
    close(parts[2] / shared, 0.96427959, 'share contributed by the third speaker')
    aa = a.graph.trace(a.mass['Q15858'])[-1]
    ak = k.graph.trace(a.mass['Q15858'])[-1]
    ka = a.graph.trace(k.mass['Q15858'])[-1]
    close(((ak - kk) + (aa - ka)) / 2, 0.00913022, 'molecular contribution')
    close(((ka - kk) + (aa - ak)) / 2, 0.00081892, 'route contribution')
    for acc, z in [('Q9Y5N1', -3.117872), ('O60341', -5.031847), ('Q15858', -5.711257)]:
        close(k.candidate[acc].raw, z, acc + ' inversion', 1.5e-6)
    print('Measured carrier channels, calibration, contact operators and public ranking scores checked')


if __name__ == '__main__':
    audit()
