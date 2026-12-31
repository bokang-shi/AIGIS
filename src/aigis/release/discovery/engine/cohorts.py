import numpy as np

SEQSTRIDE = 30000


def encodepair(g, seq):
    return np.asarray(g, dtype="i8") * SEQSTRIDE + np.asarray(seq)


def writezip(name, **args):
    name.parent.mkdir(exist_ok=True, parents=True)
    with name.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **args)
    name.with_suffix(".part").replace(name)
