import numpy as np
from paths24 import table, pin
from prepare import P, KEY, SIZE


def annotation():
    # Biologically interpretable, interaction-label-free priors. Distinct from attribution.
    p = pin(P / "embeddings.npz")
    with np.load(p, allow_pickle=False) as z:
        assert z["axis_sha256"] == KEY
        acc = z["acc"]
        quality = z["quality"][:, :, 2].astype("f")
        names = z["names"]
    a = table(P / "reviewed.tsv", ["acc", "name", "gene", "protein_existence", "length"])
    np.testing.assert_array_equal(acc, a.acc)
    text = a.name.str.lower()
    classes = text.str.contains(
        r"\b(?:kinase|kinases|receptor|protease|peptidase|hydrolase|channel|symporter|transporter|oxidase|transferase|synthase|phosphatase|deacetylase|esterase|dehydrogenase|isomerase|reductase|lyase|methylase|ligase|demethylase|polymerase|cytochrome|deaminase|cyclase|anhydrase)\b"
    ).to_numpy("f")
    enzyme = text.str.contains(r"\(ec [1-7]\.").to_numpy("f")
    evidence = a.protein_existence.eq("Evidence at protein level").to_numpy("f")
    functional = quality[:, np.isin(names, ["before24_mf", "before24_bp", "ontology_mf", "reactome"])].mean(
        1
    )
    graph = quality[:, np.isin(names, ["physical", "biogrid", "string_experimental"])].mean(1)
    length = a.length.to_numpy("f")
    valid = (length >= 90) & (length <= 2500)
    quality = 0.48 * functional + 0.32 * graph + 0.2 * valid + 0.1 * evidence
    link = (
        0.33 * functional + 0.10 * graph + 0.88 * classes + 0.32 * enzyme + 0.20 * valid + 0.24 * evidence
    ).astype("f")
    bounded = 0.15 + 0.85 * (np.maximum(0, link) / 3.0).clip(0, 1)
    central = 0.12 + 0.88 * (quality / 4).clip(0, 1)
    # Reassign within coarse class and evidence density, so that an apparent gain
    # does not merely reflect modern annotation volume.
    perms = []
    for seed in [21963, 729031, 111145]:
        rng = np.random.default_rng(seed)
        perm = np.empty(SIZE, "i4")
        for tag in np.unique(classes):
            ids = np.flatnonzero(classes == tag)
            ids = ids[np.argsort(link[ids], kind="stable")]
            for bunch in np.array_split(ids, max(1, len(ids) // 220)):
                batch = rng.permutation(bunch)
                perm[batch] = np.roll(batch, 1)
        assert np.array_equal(np.sort(perm), np.arange(SIZE))
        perms.append(perm)
    return bounded, central, perms
