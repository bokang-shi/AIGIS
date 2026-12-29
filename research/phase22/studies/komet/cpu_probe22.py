"""Independent CPU portability probe for one fresh historical Komet full-data seed."""

import os
from pathlib import Path
import time
import numpy as np
import torch
import km_match22 as km

c = km.c


def probe():
    assert __debug__ and 'F5_REVIEW' not in os.environ
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and not torch.cuda.is_available()
    threads = int(os.environ['THREADS'])
    assert threads == 20
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    root = Path(os.environ['F5_KM']).resolve()
    prior = Path(os.environ['F5_FAMILY']).resolve()
    output = root / 'cpu'
    assert not root.is_relative_to(c.HERE.parent) and not root.is_relative_to(prior)
    device = torch.device('cpu')
    started = time.monotonic()
    arrays = c.verify(root / 'materialsA', prior / 'materialsA')
    authors = c.authors(root / 'materialsA', torch, device)
    fit, q, role = c.role(arrays, 'F')
    plan = dict(
        method=km.recipe(),
        programme=c.digest(Path(__file__)),
        threads=threads,
        source=role,
        seed=c.STARTS[0],
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    y, axis = km.protein(output, plan, arrays['proteins'], device)
    print('READY', round(time.monotonic() - started, 3), axis, flush=True)
    card = output / 'cpu.json'
    model = output / 'state.npz'
    predictions = output / 'cpu.npz'
    if not card.exists():
        margins, learned, timing = km.train(authors, arrays, y, fit, q, c.STARTS[0], device)
        c.save(model, learned)
        c.save(predictions, dict(values=margins, rows=q))
        with np.load(model, allow_pickle=False) as z:
            km.reload(z, arrays, y, q, margins, fit, device)
        c.save(
            card,
            dict(
                source=plan,
                model=c.digest(model),
                output=c.digest(predictions),
                projection=timing['projection'],
                optimisation=timing['optimisation'],
                seconds=time.monotonic() - started,
                protein=axis,
                digest=c.vector(margins),
                first=float(learned['objective'][0]),
                last=float(learned['objective'][-1]),
            ),
        )
    result = c.read(card)
    assert result['source'] == plan and result['model'] == c.digest(model)
    assert result['output'] == c.digest(predictions)
    print(
        'VERIFIED',
        round(result['seconds'], 2),
        round(result['projection'], 2),
        round(result['optimisation'], 2),
        result['digest'],
        flush=True,
    )


if __name__ == '__main__':
    probe()
