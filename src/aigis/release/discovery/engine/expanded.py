import numpy as np
from paths24 import A, P7, E, read, table


def parents(address):
    ids = read(A / "identity.npz", "mid", "nc", "g", "raw", "fp")
    nc = int(ids["nc"])
    c = table(P7 / "allowed_reference.tsv.gz", ["smiles"]).smiles.to_numpy()
    assert len(c) == nc
    ret = np.empty(len(address), dtype=object)
    use = np.flatnonzero(address >= nc)
    ret[address < nc] = c[address[address < nc]]
    mids = ids["mid"][address[use] - nc]
    group = mids // 4096
    for k in np.unique(group):
        src = read(E / "chem" / f"{k * 4096:07d}.npz", "mid", "sm")
        ix = np.flatnonzero(group == k)
        pos = np.searchsorted(src["mid"], mids[ix])
        np.testing.assert_equal(src["mid"][pos], mids[ix])
        ret[use[ix]] = np.char.decode(src["sm"][pos])
    return ret, ids
