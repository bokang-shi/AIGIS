"""Check paired resampling logic against literal repeated rows and locked application scores."""

import argparse
import numpy as np
import decision_uncertainty22 as b


def main(pin):
    gen = np.random.default_rng(237109)
    s = gen.integers(0, 9, 70).astype(float)
    y = gen.integers(0, 2, 70).astype(float)
    order = b.Order(s)
    w = gen.integers(0, 5, size=(27, len(s)))
    expect = []
    for j, z in enumerate(w):
        raw = np.repeat(s, z)
        q = np.repeat(y, z)
        expect.append(b.L.f5.threshold(q, raw))
        n = 7 + j
        p = order.prefix(z[None, :], np.array([n]))
        v = order.evaluate(p, s)[0]
        np.testing.assert_allclose((z * v).sum(), n)
        np.testing.assert_allclose(np.repeat(v, z), b.L.calls(raw, n))
    x = order.cutoff(w, y)
    np.testing.assert_array_equal(x, np.array(expect))
    card, z = b.L.restore(pin)
    pretend = gen.integers(0, 2, size=b.TE).astype(float)
    rows = b.assess(card, z, pretend, b.KEYS, b.PAIRS, 32)
    assert len(rows) == len(b.PAIRS) * 6 * 5
    assert len(b.interactions(card, z, pretend)) == 10
    print('PASS 27 exact repeater checks + paired products and grouped interaction calibrations on synthetic outcomes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', required=True)
    main(parser.parse_args().seal)
