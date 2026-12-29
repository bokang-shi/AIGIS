"""Fit the same Nystrom/SVM bank collection using isolated CPU workers."""

from pathlib import Path
import os
import gc
import argparse
import subprocess
import sys
import time

import numpy as np
import torch
import km_match22 as fit

c = fit.c
DEVICE = torch.device('cpu')
PRIMARY = [(x, c.STARTS[0]) for x in c.NUCLEUS]
FULL = [(x, seed) for x in c.BANKS for seed in c.STARTS]
ORDER = PRIMARY + [p for p in FULL if p not in PRIMARY]
assert len(ORDER) == 108 and len(set(ORDER)) == 108


def point(home, authors, arrays, protein, axis, role, seed, recipe, threads, *, test=None):
    if test is None:
        eligible, query, info = c.role(arrays, role)
        steps, dimensions = c.ROUNDS, (3000, 1000)
    else:
        eligible, query, info, steps, dimensions = test
        assert role == 'toy' and steps == 3 and dimensions == (64, 16)
    name = role + '_' + str(seed)
    model = home / 'fits' / (name + '.npz')
    scores = home / 'scores' / (name + '.npz')
    receipt = home / 'fits' / (name + '.json')
    header = dict(plan=recipe, axis=axis, reference=info, seed=seed)
    source = dict(
        device='cpu',
        threads=threads,
        program=c.digest(Path(__file__)),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        processor=torch.backends.cpu.get_cpu_capability(),
    )
    if not receipt.exists():
        start = time.monotonic()
        prediction, state, timing = fit.train(
            authors, arrays, protein, eligible, query, seed, DEVICE, steps, dimensions
        )
        c.save(model, state)
        c.save(scores, dict(values=prediction, rows=query))
        record = dict(
            header=header,
            model=c.digest(model),
            values=c.digest(scores),
            estimate=c.vector(prediction),
            dimensions=list(state['w'].shape),
            first=float(state['objective'][0]),
            last=float(state['objective'][-1]),
            seconds=timing,
            platform='cpu',
            peak=0,
            context=source,
        )
        assert np.isfinite(prediction).all() and record['first'] >= record['last'] > 0
        del state
        with np.load(model, allow_pickle=False) as restored:
            fit.reload(restored, arrays, protein, query, prediction, eligible, DEVICE)
        record['total'] = time.monotonic() - start
        c.save(receipt, record)
        print('CLOSED', name, 'seconds', round(record['total'], 3), 'objective', round(record['last'], 6), flush=True)
    old = c.read(receipt)
    assert old['header'] == header and old['context'] == source and old['model'] == c.digest(model)
    assert old['values'] == c.digest(scores)
    with np.load(scores, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['rows'], query)
        forecast = z['values']
    assert forecast.shape == query.shape and c.vector(forecast) == old['estimate'] and np.isfinite(forecast).all()
    return forecast, dict(
        model=old['model'], receipt=c.digest(receipt), scores=old['values'], platform='cpu', peak=0, total=old['total']
    )


def CPU(threads):
    if (
        not __debug__
        or 'F5_REVIEW' in os.environ
        or os.environ.get('CUDA_VISIBLE_DEVICES') != '-1'
        or torch.cuda.is_available()
    ):
        raise RuntimeError('Use a CPU allocation with no evaluation material and assertions enabled.')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def bootstrap(config):
    assert 1 <= config.workers <= 20 and 1 <= config.threads <= 20
    assert config.workers * config.threads <= int(os.environ.get('THREADS', os.environ.get('NCPUS', '1')))
    CPU(config.threads)
    root, prior, home = (p.resolve() for p in (config.material, config.prior, config.destination))
    assert not any(home.is_relative_to(p) for p in (root, prior, c.HERE))
    origin = fit.recipe()
    arrays = c.verify(root, prior)
    context = dict(recipe=origin, roles=c.issuance(arrays))
    manifest = home / 'design.json'
    policy = home / 'cpu-profile.json'
    signature = dict(
        program=c.digest(Path(__file__)),
        workers=config.workers,
        threads=config.threads,
        source=origin,
        device='cpu',
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )
    if config.worker is None:
        if not manifest.exists():
            c.save(manifest, context)
        if not policy.exists():
            c.save(policy, signature)
    assert c.read(manifest) == context and c.read(policy) == signature
    basis, axis = fit.protein(home, origin, arrays['proteins'], DEVICE)
    authors = c.authors(root, torch, DEVICE)
    return home, arrays, authors, basis, axis, origin


def issue(home, records, axis, arrays, authors, base, recipe, t0, threads):
    early = len(records) == len(PRIMARY)
    key = 'pilot' if early else 'completed'
    assert records == (PRIMARY if early else FULL)
    legs = {}
    values = {}
    for role, seed in records:
        path = role + '_' + str(seed)
        assert (home / 'fits' / (path + '.json')).is_file()
        values[path], legs[path] = point(home, authors, arrays, base, axis, role, seed, recipe, threads)
    output = home / (key + '.npz')
    if not output.exists():
        c.save(output, values)
    with np.load(output, allow_pickle=False) as z:
        assert set(z.files) == set(legs)
        for k, x in values.items():
            np.testing.assert_array_equal(x, z[k])
    duration = time.monotonic() - t0
    result = dict(
        design=c.digest(home / 'design.json'),
        product=c.digest(output),
        models=legs,
        elapsed=duration,
        axis=axis,
        cpu=c.digest(home / 'cpu-profile.json'),
    )
    stamp = home / (key + '.json')
    if not stamp.exists():
        c.save(stamp, result)
    published = c.read(stamp)
    assert all(v == published[k] for k, v in result.items() if k != 'elapsed')
    print('Verified', key, len(records), 'CPU fits after', round(duration, 2), 's', c.digest(stamp), flush=True)


def run(options):
    started = time.monotonic()
    home, arrays, authors, basis, axis, recipe = bootstrap(options)
    if options.worker is not None:
        assert 0 <= options.worker < options.workers
        for role, seed in ORDER[options.worker :: options.workers]:
            point(home, authors, arrays, basis, axis, role, seed, recipe, options.threads)
            gc.collect()
        return
    print('READY', options.workers, options.threads, 'axis', axis, flush=True)
    env = {
        **os.environ,
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': str(options.threads),
        'MKL_NUM_THREADS': str(options.threads),
    }
    arguments = [sys.executable, '-B', str(Path(__file__).resolve()), *sys.argv[1:]]
    jobs = [subprocess.Popen([*arguments, '--worker', str(i)], env=env) for i in range(options.workers)]

    def pilot():
        return all((home / 'fits' / (x + '_' + str(seed) + '.json')).is_file() for x, seed in PRIMARY)

    def announce():
        issue(home, PRIMARY, axis, arrays, authors, basis, recipe, started, options.threads)

    sent = False
    while any(job.poll() is None for job in jobs):
        if not sent and pilot():
            announce()
            sent = True
        time.sleep(2)
    ret = [job.wait() for job in jobs]
    assert not any(ret), ret
    if not sent:
        announce()
    issue(home, FULL, axis, arrays, authors, basis, recipe, started, options.threads)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--material', type=Path, required=True)
    p.add_argument('--prior', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--threads', type=int, required=True)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--worker', type=int)
    run(p.parse_args())
