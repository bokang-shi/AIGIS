"""Locked quantile and coverage rules shared by the F5 calibration studies."""

import numpy as np
import reciprocal_train22 as t
import decision_uncertainty22 as S

T,V,N,D=t.T,t.V,t.N,t.D
COSTS=(1629,1842,2338)
COVERAGE=(5,10,20,30,40,50,60,75,90)


def mid(q, sample):
    s = np.sort(sample)
    assert len(s) > 0 and np.isfinite(s).all() and np.isfinite(q).all()
    return (np.searchsorted(s, q, side='left') + np.searchsorted(s, q, side='right')) / (2 * len(s))


def policy(score, labels):
    v = score[:V]
    cut = S.Order(v).cutoff(np.ones((1, V)), labels)[0]
    assert np.isfinite(cut)
    return cut


def coverage(score, cut):
    strength = np.abs(mid(score, score[:V]) - float(mid(np.array([cut]), score[:V])[0]))
    desired = (np.asarray(COVERAGE) * V + 50) // 100

    def issue(values):
        choices = np.sort(values[:V])[::-1][desired - 1]
        counts = values[None, :] >= choices[:, None]
        actual = counts[:, :V].sum(1)
        assert np.all(actual >= desired) and np.all((values[None, :V] > choices[:, None]).sum(1) < desired)
        assert np.all(np.diff(choices) <= 0)
        return choices, counts

    alpha, calls = issue(score)
    beta, kept = issue(strength)
    return alpha, beta, calls, kept
