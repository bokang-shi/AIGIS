"""Exact transfer from the existing eligible AIGIS ligand banks to public query structures."""

from . import rapid


def hits(ref, q, threads=3, s=128, allviews=False):
    ix, v = rapid.search(ref, q, k=s, nt=threads, each=1 if allviews else 2, dice=True)
    t = v[:, 0, 0] / (2.0 - v[:, 0, 0])
    if allviews:
        return dict(sim=v, index=ix, tanimoto=t)
    return dict(sim=v[:, -1], index=ix[:, -1], tanimoto=t)
