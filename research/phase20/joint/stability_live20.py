"""Opt-in sensitivity analysis using an already loaded, pinned adaptive worker."""
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import stability20 as tools
else:
    import stability20 as tools


def check(supply, worker, packet, orders, result):
    """Recompute library interactions while reusing fixed molecular evidence.

    Call immediately after worker.apply(packet, orders). The caller authenticates
    supply20 and its assets before constructing that worker. No model or outcome
    data are loaded here. Caller eligibility is recomputed and compared exactly.
    """
    if not __debug__ or worker.session.mode != 'frozen' or worker.role != 'mean':
        raise ValueError('Requires the standard frozen adaptive worker')
    if worker.session.fold is not None or getattr(packet, 'role', None) is not None:
        raise ValueError('A diagnostic fold cannot serve a fresh library')
    n = len(packet.fp)
    engine = worker.engine
    with threadpool_limits(1, user_api='blas'):
        view, inputs, voters = supply.prepare(engine, packet, orders)
        np.testing.assert_array_equal(~view.blocked, result.eligible)
        if result.representatives != voters:
            raise ValueError('Mismatched approved voter count')
        keys = engine.legacy.service.dual.base.keys(view.strings, view.fp)
        shape = tools.plan(view.fp, *keys, result.eligible)
        np.testing.assert_array_equal(shape.allowed, result.eligible)
        if len(shape.addresses) != voters:
            raise ValueError('Mismatched aliases in sensitivity check')
        trials = np.full((tools.REPEATS, n, 10), -1, 'i2')
        if voters < 2 * tools.PARTS:
            return tools.measure(result.order, trials, shape)
        # The Gallery predicts each structure independently. Reuse only that
        # evidence. The forest and every other vote see the reduced library.
        gallery = engine.gallery.offer(view.fp, shape.allowed, role=worker.role)
        np.testing.assert_array_equal(gallery.use, shape.allowed)
        np.testing.assert_array_equal(gallery.positions, np.flatnonzero(shape.allowed))
        positions = np.full(n, -1, 'i4')
        positions[gallery.positions] = np.arange(len(gallery.positions))

        def recompute(rows):
            if (positions[rows] < 0).any():
                raise ValueError('A protected molecule was nominated')
            sub = SimpleNamespace(
                fp=view.fp[rows], strings=[view.strings[int(i)] for i in rows],
                native=view.native[rows], raw={k: v[rows] for k, v in view.raw.items()},
                blocked=view.blocked[rows], primary=view.primary[rows], distant=view.distant[rows])
            ten = {k: v[rows] for k, v in inputs.items()}

            def offer(fp, eligible, *, role):
                if role != worker.role:
                    raise ValueError('Molecular role changed in a partial library')
                np.testing.assert_array_equal(fp, sub.fp)
                np.testing.assert_array_equal(eligible, ~sub.blocked)
                return SimpleNamespace(names=gallery.names, eligible=gallery.eligible,
                                       positions=np.arange(len(rows)), use=eligible,
                                       raw=gallery.raw[positions[rows]])

            small = SimpleNamespace(legacy=engine.legacy, forest=engine.forest,
                                    gallery=SimpleNamespace(offer=offer))
            ranked = supply.strategy.infer(small, sub, ten, role=worker.role,
                                           controls=False, search=worker.search)
            np.testing.assert_array_equal(ranked.eligible, ~sub.blocked)
            output = ranked.orders['pure']
            if output.dtype.kind != 'i' or output.min() < 0 or output.max() >= len(worker.session.ok):
                raise ValueError('Invalid catalogue address in a partial library')
            if not worker.session.ok[output].all():
                raise ValueError('Ineligible target in a partial library')
            return output

        for j, rows in tools.subsets(shape):
            trials[j, rows] = recompute(rows)
        return tools.measure(result.order, trials, shape)
