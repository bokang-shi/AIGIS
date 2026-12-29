"""A resumable Komet comparison on historical F5 training roles. No evaluation outcomes."""

import gc
import time
import numpy as np
import torch
import km_sources22 as c

DEVICE = torch.device('cuda')


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def recipe():
    return dict(
        protocol=c.digest(c.HERE / 'MATCH.md'),
        training_source=c.digest(c.HERE / 'km_match22.py'),
        tables=c.digest(c.HERE / 'km_sources22.py'),
        authors=c.METHOD,
        material=c.MATERIAL,
        input=c.SIGNATURE,
        starts=list(c.STARTS),
        exponent=c.EXPONENT,
        steps=c.ROUNDS,
        train=c.TRAIN,
        validation_outcomes=False,
        assessment_outcomes=False,
    )


def tensor(x, device):
    return torch.as_tensor(x, device=device)


def axes(kernel, device):
    K = tensor(kernel, device)
    u, s, _ = torch.svd(K)
    values = u * torch.sqrt(s)
    result = torch.nn.functional.normalize(values - values.mean(dim=0), dim=1)
    assert torch.isfinite(result).all() and result.dtype == torch.float32
    return result


def protein(home, plan, kernel, device):
    stored = home / 'protein.npz'
    header = home / 'protein.json'
    if not header.exists():
        result = axes(kernel, device)
        x = result.cpu().numpy()
        c.save(stored, dict(Y=x))
        c.save(header, dict(source=plan, sha256=c.digest(stored), axis=c.vector(x)))
    old = c.read(header)
    assert old['source'] == plan and old['sha256'] == c.digest(stored)
    with np.load(stored, allow_pickle=False) as z:
        y = z['Y']
    assert c.vector(y) == old['axis'] and np.isfinite(y).all()
    assert y.shape == kernel.shape
    return tensor(y, device), old['axis']


def molecular(authors, encoded, d, fit, seed, device, dimensions=(3000, 1000)):
    assert encoded.any(1).all()
    mask = np.zeros(len(encoded), bool)
    mask[d[fit]] = True
    ordered = np.argsort(~mask, kind='stable')
    n = int(mask.sum())
    assert mask[ordered[:n]].all() and not mask[ordered[n:]].any()
    n1, n2 = min(n, dimensions[0]), min(n, dimensions[1])
    fp = tensor(np.unpackbits(encoded[ordered], axis=1), device).float()
    torch.manual_seed(seed)
    np.random.seed(seed)
    centres = np.sort(np.random.RandomState(seed).permutation(n)[:n1])
    assert np.isin(ordered[centres], d[fit]).all()
    low = authors['Nystrom_X_cn'](n1, n2, len(ordered), fp, n)
    out = low.new_zeros((len(encoded), n2))
    out[tensor(ordered, device)] = low
    assert torch.isfinite(out).all()
    return out, ordered[centres].astype('i4')


def predict(X, Y, w, b, d, t, chunk=2048):
    with torch.no_grad():
        return (
            torch.cat([((Y @ w)[t[i : i + chunk]] * X[d[i : i + chunk]]).sum(1) + b for i in range(0, len(t), chunk)])
            .cpu()
            .numpy()
        )


def train(authors, arrays, Y, fit, q, seed, device, steps=c.ROUNDS, dimensions=(3000, 1000)):
    started = time.monotonic()
    X, centres = molecular(authors, arrays['x'], arrays['drug'], fit, seed, device, dimensions)
    groups = arrays['protein']
    d = tensor(arrays['drug'].astype('i8'), device)
    t = tensor(groups.astype('i8'), device)
    legal = tensor(fit.astype('i8'), device)
    y = tensor(arrays['training_label'][fit], device).float() * 2.0 - 1.0
    sync(device)
    feature_sec = time.monotonic() - started
    torch.manual_seed(seed * 100 + c.EXPONENT)
    w, b, curve = authors['SVM_bfgs'](X, Y, y, d[legal], t[legal], 10.0**c.EXPONENT, niter=steps)
    sync(device)
    training_sec = time.monotonic() - started - feature_sec
    held = tensor(q.astype('i8'), device)
    values = predict(X, Y, w, b, d[held], t[held])
    assert len(curve) == steps and np.isfinite(curve).all() and np.isfinite(values).all()
    learned = dict(
        w=w.detach().cpu().numpy(),
        bias=b.detach().cpu().numpy(),
        X=X.cpu().numpy(),
        centres=centres,
        objective=np.asarray(curve),
    )
    return values, learned, dict(projection=feature_sec, optimisation=training_sec)


def reload(model, arrays, Y, q, score, fit, device):
    assert np.isin(model['centres'], arrays['drug'][fit]).all()
    preds = predict(
        tensor(model['X'], device),
        Y,
        tensor(model['w'], device),
        tensor(model['bias'], device),
        tensor(arrays['drug'][q].astype('i8'), device),
        tensor(arrays['protein'][q].astype('i8'), device),
    )
    np.testing.assert_array_equal(preds, score)


def course(home, authors, arrays, Y, axis, bank, seed, identity, device):
    fit, q, info = c.role(arrays, bank)
    token = bank + '_' + str(seed)
    location = home / 'fits' / (token + '.npz')
    file = home / 'scores' / (token + '.npz')
    receipt = home / 'fits' / (token + '.json')
    header = dict(plan=identity, axis=axis, reference=info, seed=seed)
    if not receipt.exists():
        start = time.monotonic()
        score, outputs, seconds = train(authors, arrays, Y, fit, q, seed, device)
        c.save(location, outputs)
        c.save(file, dict(values=score, rows=q))
        checkpoint = dict(
            header=header,
            model=c.digest(location),
            values=c.digest(file),
            estimate=c.vector(score),
            dimensions=list(outputs['w'].shape),
            first=float(outputs['objective'][0]),
            last=float(outputs['objective'][-1]),
            seconds=seconds,
            platform=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            accelerator=torch.version.cuda,
        )
        del outputs
        with np.load(location, allow_pickle=False) as raw:
            reload(raw, arrays, Y, q, score, fit, device)
        checkpoint['total'] = time.monotonic() - start
        checkpoint['peak'] = torch.cuda.max_memory_allocated()
        c.save(receipt, checkpoint)
        print(
            'COMPLETED',
            token,
            len(q),
            round(seconds['projection'], 3),
            round(seconds['optimisation'], 3),
            round(checkpoint['total'], 3),
            checkpoint['peak'],
            flush=True,
        )
    tag = c.read(receipt)
    assert tag['header'] == header and tag['model'] == c.digest(location) and tag['values'] == c.digest(file)
    with np.load(file, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['rows'], q)
        score = z['values']
    assert c.vector(score) == tag['estimate'] and np.isfinite(score).all()
    return score, dict(
        model=tag['model'],
        receipt=c.digest(receipt),
        scores=tag['values'],
        total=tag['total'],
        platform=tag['platform'],
        peak=tag['peak'],
    )


def run(folder, prior, home, pilot):
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = recipe()
    tick = time.monotonic()
    arrays = c.verify(folder, prior)
    roles = c.issuance(arrays)
    implementation = c.authors(folder, torch, DEVICE)
    plan = dict(recipe=identity, roles=roles)
    planfile = home / 'design.json'
    if not planfile.exists():
        c.save(planfile, plan)
    assert c.read(planfile) == plan
    Y, axis = protein(home, identity, arrays['proteins'], DEVICE)
    print('PREFLIGHT', torch.cuda.get_device_name(), round(time.monotonic() - tick, 3), axis, flush=True)
    studies = list(c.NUCLEUS) if pilot else list(c.BANKS)
    starts = list(c.STARTS[:1]) if pilot else list(c.STARTS)
    book = {}
    payload = {}
    for name in studies:
        for seed in starts:
            key = name + '_' + str(seed)
            values, info = course(home, implementation, arrays, Y, axis, name, seed, identity, DEVICE)
            book[key] = info
            payload[key] = values
        gc.collect()
    key = 'pilot' if pilot else 'completed'
    assert len(book) == (3 if pilot else 108) and identity == recipe()
    out = home / (key + '.npz')
    card = home / (key + '.json')
    if not out.exists():
        c.save(out, payload)
    with np.load(out, allow_pickle=False) as f:
        assert set(f.files) == set(payload)
        for k, v in payload.items():
            np.testing.assert_array_equal(v, f[k])
    audit = dict(
        design=c.digest(planfile), product=c.digest(out), models=book, elapsed=time.monotonic() - tick, axis=axis
    )
    if not card.exists():
        c.save(card, audit)
    saved = c.read(card)
    assert all(audit[k] == saved[k] for k in ('design', 'product', 'models', 'axis'))
    print('AUDIT', key, len(book), c.digest(card), round(audit['elapsed'], 3), flush=True)
