import unittest

import numpy as np
from aigis.phase16.profile_relay import Relay, co_profiles, donor_weights, top_graph
from scipy.sparse import csr_matrix


def test_opposite_response():
    a = csr_matrix(np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0]], "f"))
    b = csr_matrix(np.array([[0, 1, 1], [1, 0, 0], [1, 0, 1], [0, 1, 1]], "f"))
    seen, active, phi = co_profiles(a, b, shrinkage=4.0)
    assert seen[0, 1] == 1.0 and active[0, 1] == 0.0 and phi[0, 1] == -0.5
    assert not (phi.toarray()[:, 2]).any()


def test_disjoint_relay():
    rng = np.random.default_rng(600)
    x = rng.choice([0, 1, -1], size=(172, 24), p=[0.65, 0.2, 0.15])
    x[:, 0] = 1
    a = csr_matrix((x > 0).astype("f"))
    b = csr_matrix((x < 0).astype("f"))
    g = top_graph(rng.normal(size=(24, 24)), 12)
    index = np.array([[0, 1, 5, 8, 0], [3, 99, 3, 150, 99]])
    sim = np.array([[0.9, 0.6, 0.6, 0.5, 0.9], [0.65, 0.5, 0.65, 0.43, 0.5]])
    weights = donor_weights(index, sim, np.diff((a + b).indptr))
    np.testing.assert_array_equal(np.diff(weights.indptr), [4, 3])
    np.testing.assert_allclose(weights.toarray().sum(1), 1.0, atol=1.0e-6)
    rule = Relay.fit(a, b, {"x": g})
    for disjoint in (False, True):
        _, pa, pb = next(rule.score(weights, a, b, disjoint=disjoint))
        for signal, pred in [(a, pa), (b, pb)]:
            target = signal.toarray() @ g.toarray()
            if disjoint:
                target[x != 0] = 0.0
                np.testing.assert_allclose(pred.toarray()[:, 0], 0.0, atol=1.0e-6)
            np.testing.assert_allclose(
                pred.toarray(), weights.toarray() @ target, atol=1.0e-6
            )


def test_single_target_neighbour():
    a = csr_matrix(np.eye(2, dtype="f"))
    b = csr_matrix(a.shape, dtype="f")
    graph = top_graph([[1.0, 0.5], [0.5, 1.0]], 1)
    rule = Relay.fit(a, b, {"v": graph})
    _, x, y = next(rule.score(a, a, b))
    np.testing.assert_allclose(x.toarray(), [[0.0, 0.5], [0.5, 0.0]])
    assert not y.nnz


class TestProfileRelay(unittest.TestCase):
    test_opposite_response = staticmethod(test_opposite_response)
    test_disjoint_relay = staticmethod(test_disjoint_relay)
    test_single_target_neighbour = staticmethod(test_single_target_neighbour)
