"""Select the broad ranking rule solely on later structures within release 34."""

from .broadbank import PUB
import numpy as np

LOCK = PUB / "frozen.json"


def relative(v):
    # Differences between the two highest scores set the scale too noisily.
    # Use spread near the first ten, with a lower bound for ties.
    a = np.sort(v, axis=1)[:, -14:]
    base = a[:, -1:]
    return (v - base) / np.maximum(0.125, a.std(1, keepdims=True))


def assemble(d, models, weights):
    ret = np.zeros_like(d[models[0]])
    for k, b in zip(models, weights):
        ret += float(b) * relative(d[k])
    return ret
