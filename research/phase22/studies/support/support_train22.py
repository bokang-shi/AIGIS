"""Resumable support learning with explicit per-protein exclusion checks."""

from pathlib import Path
import os
import time
import numpy as np

import support_packet22 as cfg
import support_edges22 as edges


def log(*items):
    print(time.strftime('%H:%M:%S', time.gmtime()), *items, flush=True)


def inputs_for_shard(dest, inputs):
    design = cfg.load(dest / 'design.json')
    assert design['source'] == cfg.sources() and design['roles'] == cfg.sha(dest / 'roles.npz')
    assert design['layout'] == cfg.LAYOUT and design['inputs'] == cfg.prior.FORMAT and not design['extra_outcomes']
    assert design['budget'] == cfg.BANK and design['labelled'] == cfg.TR
    return cfg.packet(inputs)


def role(home, block, seed, method):
    tag = f'b{block.fold:02d}_{method}_{seed}'
    return tag, home / (tag + '.pt'), home / (tag + '.npz'), home / (tag + '.json')


def inspect(home, block, seed, method, identity):
    tag, file, vec, stamp = role(home, block, seed, method)
    card = cfg.load(stamp)
    assert card['identity'] == identity and card['objective'] == method and card['seed'] == seed
    assert card['model'] == cfg.sha(file) and card['vec'] == cfg.sha(vec)
    assert card['reloaded'] and not card['extra_outcomes']
    with np.load(vec, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ix'], block.query)
        score = z['margins']
        assert score.shape == (len(block.query),) and np.isfinite(score).all()
        assert card['score'] == cfg.sig(score)
    return score, dict(weights=file.name, digest=card['model'], record=cfg.sha(stamp), scores=card['score'])


def compute(home, block, kernels, receipt, epochs=None):
    import torch
    import support_network22 as net

    home.mkdir(exist_ok=True, parents=True)
    epochs = net.EPOCHS if epochs is None else int(epochs)
    stamp = home / f'b{block.fold:02d}_features.json'
    normal = home / f'b{block.fold:02d}_normalize.npz'
    t0 = time.monotonic()
    raw = edges.build(block, kernels)
    n = len(block.y)
    info = edges.descriptor(raw)
    stats = edges.standards(raw, n)
    if not normal.exists():
        cfg.save(normal, stats)
    with np.load(normal) as f:
        for key, x in stats.items():
            np.testing.assert_array_equal(f[key], x)
    edges.standardize(raw, stats)
    card = dict(
        scope=cfg.scope(block),
        design=receipt,
        fields=info,
        normalization=cfg.sha(normal),
        epochs=epochs,
        learning_rate=net.RATE,
        minibatch=net.BATCH,
        comparisons_per_axis=net.COMPARE,
        normalized=[cfg.sig(raw.x), cfg.sig(raw.z)],
        torch=str(torch.__version__),
        numpy=np.__version__,
        program=cfg.sha(Path(net.__file__)),
        extra_outcomes=False,
    )
    if stamp.exists():
        assert cfg.load(stamp) == card
    else:
        cfg.save(stamp, card)
    bind = cfg.sha(stamp)
    features = net.data_view(raw)
    log('prepared', block.fold, bind[:10], round(time.monotonic() - t0, 2))
    for method in cfg.OBJECTIVES:
        for seed in cfg.STARTS:
            tag, file, vec, record = role(home, block, seed, method)
            identity = f'{bind}:{tag}'
            if not record.exists():
                scores, logs, seconds = net.fit(block, features, method, seed, file, identity, epochs=epochs)
                assert len(scores) == len(block.query) and np.isfinite(scores).all()
                cfg.save(vec, dict(ix=block.query, margins=scores))
                cfg.save(
                    record,
                    dict(
                        identity=identity,
                        objective=method,
                        seed=seed,
                        model=cfg.sha(file),
                        vec=cfg.sha(vec),
                        score=cfg.sig(scores),
                        epochs=epochs,
                        training_loss=logs,
                        seconds=seconds,
                        reloaded=True,
                        extra_outcomes=False,
                    ),
                )
                log('fit', tag, round(seconds, 2), round(logs[0], 4), round(logs[-1], 4))
            y, _ = inspect(home, block, seed, method, identity)
            model = net.SupportNetwork()
            weights = net.read(file)
            assert weights['identity'] == identity
            model.load_state_dict(weights['model'])
            np.testing.assert_array_equal(y, net.infer(model, features, np.arange(n, len(block.d))))
    log('fold complete', block.fold, round(time.monotonic() - t0, 2))


def run(dest, inputs, slot):
    import torch

    assert 0 <= slot < cfg.SHARDS and os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
    torch.set_num_threads(cfg.THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_available()
    raw = inputs_for_shard(dest, inputs)
    matrices = cfg.kernels()
    signed = cfg.sha(dest / 'design.json')
    log('ready', slot, torch.__version__, np.__version__)
    for fold in range(slot, cfg.BLOCKS, cfg.SHARDS):
        block = cfg.rows(raw, fold)
        compute(dest / 'fits', block, matrices, signed)


def cell(home, block, design):
    stamp = home / f'b{block.fold:02d}_features.json'
    normal = home / f'b{block.fold:02d}_normalize.npz'
    bind = cfg.sha(stamp)
    info = cfg.load(stamp)
    assert info['scope'] == cfg.scope(block) and info['normalization'] == cfg.sha(normal)
    assert info['design'] == design and not info['extra_outcomes']
    assert info['fields']['tokens'] == list(edges.TOKENS) and info['fields']['neighbours'] == cfg.K
    vector = np.empty((len(cfg.OBJECTIVES), len(cfg.STARTS), len(block.query)), dtype='f')
    members = {}
    for j, method in enumerate(cfg.OBJECTIVES):
        for k, seed in enumerate(cfg.STARTS):
            tag = role(home, block, seed, method)[0]
            vector[j, k], members[tag] = inspect(home, block, seed, method, f'{bind}:{tag}')
    return vector, dict(
        features=bind,
        scope=cfg.scope(block),
        normalization=info['normalization'],
        models=members,
        token_counts=info['fields']['token_counts'],
        donors=info['fields']['donor_digest'],
    )


def audit(dest, inputs):
    data = inputs_for_shard(dest, inputs)
    scope = cfg.sha(dest / 'design.json')
    y = np.full((len(cfg.OBJECTIVES), len(cfg.STARTS), cfg.ALL), np.nan, dtype='f')
    seen = np.zeros(cfg.ALL, 'i4')
    payload = {}
    for fold in range(cfg.BLOCKS):
        block = cfg.rows(data, fold)
        value, info = cell(dest / 'fits', block, scope)
        y[:, :, block.query] = value
        seen[block.query] += 1
        payload[f'block{fold}'] = info
    assert (seen == 1).all() and np.isfinite(y).all()
    count = sum(len(z['models']) for z in payload.values())
    assert count == 150 and y.shape == (2, 3, cfg.ALL)
    score = dest / 'models.npz'
    if score.exists():
        with np.load(score) as z:
            np.testing.assert_array_equal(z['margins'], y)
    else:
        cfg.save(score, dict(margins=y))
    card = dict(
        design=scope,
        inputs=cfg.prior.FORMAT,
        output=cfg.sha(score),
        digest=cfg.sig(y),
        cells=payload,
        completed_models=count,
        training_labels=cfg.TR,
        training=cfg.BANK,
        extra_outcomes=False,
        scored_by=6,
        source=cfg.sources(),
        objectives=list(cfg.OBJECTIVES),
        starts=list(cfg.STARTS),
    )
    receipt = dest / 'receipt.json'
    if receipt.exists():
        assert cfg.load(receipt) == card
    else:
        cfg.save(receipt, card)
    log('verified', cfg.sha(receipt), count, 'models', cfg.sig(y))
