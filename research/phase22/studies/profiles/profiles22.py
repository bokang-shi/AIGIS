"""Structure-only D transfer from broader reference profiles. No query truth reader."""

import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = os.environ.get('THREADS', '1')
os.environ['MKL_NUM_THREADS'] = os.environ.get('THREADS', '1')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KINDS = ('population', 'ordinary', 'conditioned', 'shuffled', 'masked')
SEEDS = (960113, 866269, 792773)
ROUNDS = 21
SELECTED = (11, 16, 21)
BATCH = 256
HIDDEN = 160
STEM = 96
P_PACKET = '37d934aaa3bc3c325990863a34fd4dd53f67d982362ee67ca6b5b76cad7b64a6'
P_CARD = 'bb84b72c0260bb7d8960d19073603c35f9865f27d15e0c94c46865d1ecdc8909'
PARENT = 'inputs/brd_profiles/eligibleA_37d934aa'
PROFILE = 'profileA'
NOMINATED = 64


def log(*msg):
    print(time.strftime('%H:%M:%S', time.gmtime()), *msg, flush=True)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sig(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def commit(path, record):
    tmp = path.with_suffix('.draft' + path.suffix)
    if path.suffix == '.json':
        tmp.write_text(
            json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + '\n', encoding='utf8', newline='\n'
        )
    elif path.suffix == '.pt':
        torch.save(record, tmp)
    elif path.suffix == '.npz':
        with tmp.open('wb') as f:
            np.savez_compressed(f, **record)
    else:
        raise ValueError(path)
    tmp.replace(path)


def previous(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def payload(root):
    folder = root / PARENT
    card = folder / 'eligibility.json'
    data = folder / 'data.npz'
    assert sha(card) == P_CARD and sha(data) == P_PACKET
    info = json.loads(card.read_bytes())
    assert info['sha256'] == P_PACKET and not any(
        info[k]
        for k in ('reads_probe_truth', 'ships_development_outcomes', 'ships_probe_outcomes', 'alternate_reference')
    )
    with np.load(data, allow_pickle=False) as stream:
        arrays = {key: stream[key] for key in stream.files}
    assert set(arrays) == set(info['data']) == {'fingerprints', 'ptr', 'targets', 'nominees', 'population'}
    for k, v in arrays.items():
        note = info['data'][k]
        assert list(v.shape) == note['shape'] and str(v.dtype) == note['dtype'] and sig(v) == note['sha256']
    result = Bank(arrays, 8336)
    assert result.n == 77808 and result.m == 13924 and result.t == 6673
    assert len(result.labels) == 452769 and result.ptr[-1] == 452769
    assert arrays['population'].tolist() == [528744, 280605, 38904]
    assert np.bincount(result.strata).tolist() == [19452, 19452, 38904]
    assert result.count[result.strata == 2].sum() == 384904
    return result


class Bank:
    def __init__(self, arrays, axis):
        self.ptr = arrays['ptr'].astype(np.int64)
        self.count = np.diff(self.ptr)
        self.n = len(self.count)
        assert self.count.min() >= 1 and self.ptr[0] == 0 and self.ptr[-1] == len(arrays['targets'])
        self.m = len(arrays['nominees'])
        self.x = arrays['fingerprints']
        assert self.x.dtype == np.uint8 and self.x.shape == (self.n + self.m, 5, 256)
        assert self.x[:, 0].any(1).all()
        self.strata = (self.count >= 2).astype(np.int64) + (self.count >= 5).astype(np.int64)
        self.groups = [np.flatnonzero(self.count == k) for k in np.unique(self.count) if k >= 2]
        self.row = np.repeat(np.arange(self.n), self.count)
        self.owners = np.flatnonzero((self.count > 1) & (np.bincount(self.count)[self.count] > 1))
        self.stratum_mean = np.array([self.count[self.strata == k].mean() for k in range(3)], dtype='f')
        self.weights = arrays['population'].astype('d') / arrays['population'].sum()
        self.weights /= np.bincount(self.strata) / self.n
        freq = np.bincount(arrays['targets'], minlength=axis)
        assert len(freq) == axis
        self.support = np.flatnonzero(freq > 0)
        self.t = len(self.support)
        mapping = np.full(axis, -1, 'i4')
        mapping[self.support] = np.arange(self.t)
        self.labels = mapping[arrays['targets']]
        assert self.labels.min() == 0
        self.nominees = arrays['nominees'].astype('i4')
        assert self.nominees.shape == (self.m, NOMINATED) and self.nominees.min() >= 0 and self.nominees.max() < axis
        assert (np.diff(np.sort(self.nominees, axis=1), axis=1) > 0).all()
        self.positions = mapping[self.nominees]
        self.truth = self.packed(np.ones(len(self.labels), dtype=bool))
        assert np.unpackbits(self.truth).sum() == len(self.labels)

    def packed(self, mask):
        # Dense labels are expanded only for the sampled mini-batch.
        y = np.zeros((self.n, (self.t + 7) // 8), 'u1')
        np.bitwise_or.at(y, (self.row[mask], self.labels[mask] // 8), (1 << (self.labels[mask] % 8)).astype('u1'))
        return y

    def batch_bits(self, x, rows):
        return torch.from_numpy(np.unpackbits(x[rows], axis=1, count=self.t, bitorder='little').astype('f'))

    def features(self, index):
        return torch.from_numpy(np.unpackbits(self.x[index], axis=-1).astype('f'))

    def contexts(self, seed, epoch):
        # Expose a uniformly chosen floor(size/2) reports. Rotate within the
        # exact cardinality, without fixed points, for the placebo.
        rng = np.random.default_rng([seed, epoch, 104279])
        perm = np.lexsort((rng.random(len(self.labels)), self.row))
        offsets = np.arange(len(self.labels)) - self.ptr[self.row]
        mask = np.zeros(len(self.labels), bool)
        mask[perm] = offsets < (self.count[self.row] // 2)
        np.testing.assert_array_equal(np.add.reduceat(mask.astype('i4'), self.ptr[:-1]), self.count // 2)
        partner = np.arange(self.n)
        for ids in self.groups:
            if len(ids) >= 2:
                rolled = rng.permutation(ids)
                partner[rolled] = np.roll(rolled, 1)
        assert np.all(self.count == self.count[partner])
        np.testing.assert_array_equal(np.flatnonzero(partner != np.arange(self.n)), self.owners)
        return self.packed(mask), partner


class Encoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.stems = nn.ModuleList(
            [nn.Sequential(nn.Linear(2048, STEM, bias=False), nn.LayerNorm(STEM), nn.SiLU()) for _ in range(5)]
        )
        self.combination = nn.Sequential(
            nn.Linear(5 * STEM, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(256, HIDDEN),
            nn.LayerNorm(HIDDEN),
        )
        self.refine = nn.Sequential(
            nn.Linear(HIDDEN, 2 * HIDDEN), nn.SiLU(), nn.Dropout(0.16), nn.Linear(2 * HIDDEN, HIDDEN)
        )
        self.scalar = nn.Sequential(nn.Linear(HIDDEN, 64), nn.SiLU(), nn.Linear(64, 3))
        self.embed = nn.Embedding(3, 2 * HIDDEN)
        self.connect = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN), nn.LayerNorm(HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN)
        )
        self.norm = nn.LayerNorm(HIDDEN)
        self.decoder = nn.Linear(HIDDEN, size)
        self.offset = nn.Parameter(torch.zeros(3, size))
        nn.init.normal_(self.embed.weight, std=0.08)

    def base(self, x):
        pieces = [stem(x[:, j]) for j, stem in enumerate(self.stems)]
        h = self.combination(torch.cat(pieces, dim=-1))
        return h + self.refine(h)

    def conditional(self, h, state):
        if state is None:
            return h
        gain, bias = self.embed(state).chunk(2, dim=-1)
        return h * (1 + gain.tanh()) + bias

    def readout(self, h, state):
        logits = self.decoder(self.norm(h))
        return logits if state is None else logits + self.offset[state]

    def reconstruct(self, h, state, exposed):
        # This path is training-only. The hidden answer is excluded from
        # both the true and the reassigned input context.
        vector = exposed @ self.decoder.weight
        vector /= exposed.sum(1, keepdim=True).clamp_min(1.0).sqrt()
        return self.readout(h + self.connect(vector), state)


def objective(logits, target):
    # Optimise both the mean log probability per report and the mass on
    # any report. The latter is insensitive to ordering among reports.
    normal = torch.logsumexp(logits, dim=1)
    average = normal - (logits * target).sum(1) / target.sum(1).clamp_min(1.0)
    any_one = normal - torch.logsumexp(logits.masked_fill(target == 0, -1.0e8), dim=1)
    return 0.75 * average + 0.25 * any_one


def loss(net, bank, ids, kind, aux):
    truth = bank.batch_bits(bank.truth, ids)
    labels = torch.from_numpy(bank.strata[ids])
    h = net.base(bank.features(ids))
    state = None if kind in ('population', 'ordinary') else labels
    values = net.conditional(h, state)
    direct = net.readout(values, state)
    per_row = objective(direct, truth) + 0.45 * F.cross_entropy(net.scalar(h), labels, reduction='none')
    if kind == 'population':
        per_row = per_row * torch.from_numpy(bank.weights[bank.strata[ids]].astype('f'))
    result = per_row.mean()
    n, matched, withheld = 0, 0, 0
    if aux is not None:
        exposed, partners = aux
        valid = np.flatnonzero(partners[ids] != ids)
        n = len(valid)
        if n:
            core = ids[valid]
            seen = bank.batch_bits(exposed, core)
            redirected = bank.batch_bits(exposed, partners[core])
            blocked = (seen + redirected) > 0
            # Keep the exact same supervised hidden subset under both
            # treatments, even if a reassigned profile happens to overlap.
            remaining = truth[valid].masked_fill(blocked, 0.0)
            active = remaining.sum(1) > 0
            matched = int(active.sum())
            if matched:
                context = (seen if kind == 'masked' else redirected)[active]
                hidden = remaining[active]
                withheld = int(hidden.sum())
                assert not torch.any(context * hidden)
                prediction = net.reconstruct(values[valid][active], labels[valid][active], context)
                prediction = prediction.masked_fill(blocked[active], -1.0e8)
                result = result + 0.45 * objective(prediction, hidden).mean()
    return result, (n, matched, withheld)


def spec(bank, kind, seed):
    return dict(
        model=kind,
        seed=seed,
        train=bank.n,
        queries=bank.m,
        output_width=bank.t,
        training_labels=len(bank.labels),
        architecture=[STEM, HIDDEN],
        batch=BATCH,
        package=P_PACKET,
        eligibility=P_CARD,
        program=sha(Path(__file__)),
        target_support_sha256=sig(bank.support),
        snapshots=list(SELECTED),
        rounds=ROUNDS,
        development_outcomes=False,
        application_outcomes=False,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
    )


def check_fit(directory, kind, seed, expected=None):
    name = directory / f'{kind}_{seed}'
    meta = name.with_suffix('.json')
    approved = json.loads(meta.read_bytes())
    if expected is not None:
        assert approved['fit'] == expected
    assert approved['fit']['seed'] == seed and approved['fit']['model'] == kind
    assert approved['fit']['program'] == sha(Path(__file__)) and approved['fit']['package'] == P_PACKET
    assert approved['fit']['snapshots'] == list(SELECTED) and approved['fit']['rounds'] == ROUNDS
    assert not approved['fit']['development_outcomes'] and not approved['fit']['application_outcomes']
    assert approved['weights'] == sha(name.with_suffix('.pt'))
    assert len(approved['history']) == ROUNDS
    assert all(np.isfinite(row['loss']) for row in approved['history'])
    assert approved['last'] == sha(name.with_suffix('.last.pt'))
    return sha(meta)


def freeze_state(net):
    return {k: a.detach().clone() for k, a in net.state_dict().items()}


def fit(bank, kind, seed, directory, interrupt=None):
    directory.mkdir(parents=True, exist_ok=True)
    state = spec(bank, kind, seed)
    stem = directory / f'{kind}_{seed}'
    card = stem.with_suffix('.json')
    model = stem.with_suffix('.pt')
    path = stem.with_suffix('.last.pt')
    start = time.monotonic()
    if card.exists():
        stamp = check_fit(directory, kind, seed, state)
        log('reused', stem.name, stamp)
        return stamp
    torch.manual_seed(seed)
    net = Encoder(bank.t)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0022, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ROUNDS, eta_min=0.00020)
    history = []
    snapshots = []
    if path.exists():
        old = previous(path)
        assert old['fit'] == state
        net.load_state_dict(old['network'])
        opt.load_state_dict(old['optimizer'])
        schedule.load_state_dict(old['schedule'])
        torch.set_rng_state(old['rng'])
        history = old['history']
        snapshots = old['snapshots']
        assert len(history) == old['epoch'] and len(snapshots) == sum(e <= len(history) for e in SELECTED)
        log('resume', stem.name, len(history))
        del old
    for epoch in range(len(history) + 1, ROUNDS + 1):
        net.train()
        risk = 0.0
        exposed = np.zeros(3, np.int64)
        permutation = np.random.default_rng([seed, epoch, 671439]).permutation(bank.n)
        context = bank.contexts(seed, epoch) if kind in ('masked', 'shuffled') else None
        for first in range(0, bank.n, BATCH):
            data = permutation[first : first + BATCH]
            opt.zero_grad(set_to_none=True)
            estimate, cases = loss(net, bank, data, kind, context)
            estimate.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.5, error_if_nonfinite=True)
            opt.step()
            risk += estimate.item() * len(data)
            exposed += cases
        schedule.step()
        assert math.isfinite(risk)
        if context is not None:
            assert exposed[0] == len(bank.owners) and exposed[1] > 0 and exposed[2] >= exposed[1]
        history.append(dict(epoch=epoch, loss=risk / bank.n, matched_contexts=exposed.tolist()))
        if epoch in SELECTED:
            snapshots.append(freeze_state(net))
        if epoch == 1 or epoch % 3 == 0 or epoch in SELECTED or epoch == ROUNDS:
            commit(
                path,
                dict(
                    fit=state,
                    epoch=epoch,
                    network=net.state_dict(),
                    optimizer=opt.state_dict(),
                    schedule=schedule.state_dict(),
                    rng=torch.get_rng_state(),
                    history=history,
                    snapshots=snapshots,
                ),
            )
        log(stem.name, epoch, round(risk / bank.n, 5), exposed.tolist(), round(time.monotonic() - start, 2))
        if epoch == interrupt:
            return None
    assert len(history) == ROUNDS and len(snapshots) == len(SELECTED)
    commit(
        model,
        dict(
            fit=state,
            networks=snapshots,
            targets=torch.from_numpy(bank.support),
            means=torch.from_numpy(bank.stratum_mean),
        ),
    )
    artifact = previous(model)
    assert artifact['fit'] == state and len(artifact['networks']) == len(SELECTED)
    for weights in artifact['networks']:
        net.load_state_dict(weights)
    commit(
        card,
        dict(
            fit=state,
            history=history,
            weights=sha(model),
            last=sha(path),
            parameters=sum(p.numel() for p in net.parameters()),
            seconds_last_invocation=time.monotonic() - start,
        ),
    )
    return check_fit(directory, kind, seed, state)


@torch.inference_mode()
def output(net, x, kind, means):
    # Neither nomination nor profile size is an input to this predictor.
    h = net.base(x)
    regime = torch.softmax(net.scalar(h), dim=1)
    if kind in ('population', 'ordinary'):
        eta = torch.softmax(net.readout(h, None), dim=1)
        return -torch.expm1(-eta * (regime @ means)[:, None]), regime
    score = 0.0
    for k in range(3):
        state = torch.full((len(h),), k, dtype=torch.long)
        eta = torch.softmax(net.readout(net.conditional(h, state), state), dim=1)
        score = score + regime[:, k : k + 1] * (-torch.expm1(-eta * means[k]))
    return score, regime


def issue(bank, kind, directory, report):
    report.mkdir(parents=True, exist_ok=True)
    result = report / (kind + '.npz')
    card = report / (kind + '.json')
    metadata = {str(seed): check_fit(directory, kind, seed, spec(bank, kind, seed)) for seed in SEEDS}
    if card.exists():
        prior = json.loads(card.read_bytes())
        assert prior['members'] == metadata and prior['output'] == sha(result)
        log('verified existing', kind)
        return
    score = np.zeros((bank.m, bank.t), 'f')
    posterior = np.zeros((bank.m, 3), 'f')
    net = Encoder(bank.t)
    net.eval()
    normaliser = len(SEEDS) * len(SELECTED)
    first_check = None
    for seed in SEEDS:
        record = previous(directory / f'{kind}_{seed}.pt')
        assert record['fit'] == spec(bank, kind, seed)
        assert len(record['networks']) == len(SELECTED)
        np.testing.assert_array_equal(record['targets'].numpy(), bank.support)
        np.testing.assert_array_equal(record['means'].numpy(), bank.stratum_mean)
        for state in record['networks']:
            net.load_state_dict(state, strict=True)
            for lo in range(0, bank.m, BATCH):
                hi = min(bank.m, lo + BATCH)
                rows = slice(bank.n + lo, bank.n + hi)
                pred, count = output(net, bank.features(rows), kind, record['means'])
                if first_check is None:
                    manual, _ = output(net, bank.features(slice(bank.n, bank.n + 1)), kind, record['means'])
                    first_check = (pred[:1] - manual).abs().max().item()
                    assert first_check < 1.0e-5
                score[lo:hi] += pred.numpy() / normaliser
                posterior[lo:hi] += count.numpy() / normaliser
        del record
        log('inference', kind, seed)
    assert np.isfinite(score).all() and score.max() <= 1.00001 and score.min() >= 0.0
    np.testing.assert_allclose(posterior.sum(1), 1.0, atol=2.0e-6, rtol=0.0)
    valid = bank.positions >= 0
    responses = np.where(valid, np.take_along_axis(score, bank.positions, axis=1), 0.0).astype('f')
    assert responses.shape == bank.nominees.shape
    # Retain 32 unrestricted target proposals for the separate nomination diagnostic.
    key = np.empty((bank.m, 32), 'i2')
    mass = np.empty((bank.m, 32), 'f')
    for start in range(0, bank.m, 128):
        block = slice(start, start + 128)
        order = np.argsort(-score[block], axis=1, kind='stable')[:, :32]
        key[block] = bank.support[order]
        mass[block] = np.take_along_axis(score[block], order, axis=1)
    assert not np.any(np.diff(mass, axis=1) > 0.0)
    data = dict(score=responses, probability=posterior, supported=valid, extra=key, extra_mass=mass)
    commit(result, data)
    with np.load(result, allow_pickle=False) as z:
        assert set(z.files) == set(data)
        for k, v in data.items():
            np.testing.assert_array_equal(z[k], v)
    commit(
        card,
        dict(
            members=metadata,
            model=kind,
            nominees=sig(bank.nominees),
            output=sha(result),
            raw_columns={k: sig(v) for k, v in data.items()},
            cohort=len(posterior),
            batch_check=first_check,
            reads_query_outcomes=False,
            members_count=normaliser,
        ),
    )
    log('issued', kind, sha(card))


def audit(directory, report):
    cards = {}
    files = {}
    for kind in KINDS:
        card = report / (kind + '.json')
        out = report / (kind + '.npz')
        note = json.loads(card.read_bytes())
        assert note['output'] == sha(out) and note['model'] == kind and not note['reads_query_outcomes']
        assert note['members_count'] == len(SEEDS) * len(SELECTED)
        files[card.name] = sha(card)
        files[out.name] = sha(out)
        for seed in SEEDS:
            digest = check_fit(directory, kind, seed)
            assert digest == note['members'][str(seed)]
            stem = directory / f'{kind}_{seed}'
            own = json.loads(stem.with_suffix('.json').read_bytes())
            cards[stem.name] = dict(receipt=digest, model=own['weights'], checkpoint=own['last'])
    for seed in SEEDS:

        def matches(kind):
            return [
                x['matched_contexts'] for x in json.loads((directory / f'{kind}_{seed}.json').read_bytes())['history']
            ]

        assert matches('shuffled') == matches('masked')
        assert not any(sum(x) for x in matches('conditioned'))
    tag = report / 'audit.json'
    summary = dict(
        program=sha(Path(__file__)),
        packet=P_PACKET,
        eligibility=P_CARD,
        fit_receipts=cards,
        issued_files=files,
        complete=len(cards),
        nominees=note['nominees'],
    )
    if tag.exists():
        assert json.loads(tag.read_bytes()) == summary
    else:
        commit(tag, summary)
    log('audited', len(cards), sha(tag))
