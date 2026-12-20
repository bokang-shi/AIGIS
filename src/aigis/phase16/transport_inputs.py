"""Input transformations for the candidate transport receiver.

All ligand records, catalogue order, pretrained representations and fitted
rotations come from the caller. Keep the feature and candidate orders aligned.
"""

import numpy as np

WINDOW_ORDER = (
    "fingerprint",
    "graph",
    "text",
    "fingerprint_many",
    "graph_many",
    "text_many",
)
COLUMNS = [
    "logfreq",
    "loc_unique",
    "logdegree",
    "profile",
    "logmass",
    "megapanel",
    "human",
    "base_prob",
    "base_softgap",
    "base_entropy",
    "base_rank",
    "base_firstgap",
    "refwide_prob",
    "refwide_softgap",
    "refwide_rank",
    "set_prob",
    "set_softgap",
    "set_entropy",
    "set_rank",
    "set_spread",
    "set_firstgap",
    "wide_prob",
    "wide_softgap",
    "wide_rank",
    "parent_vote",
    "setonly_vote",
    "locals_vote",
    "profile_vote",
    "fusion_vote",
    "targetwide_vote",
    "catalogue_vote",
    "graph_scan_vote",
    "text_scan_vote",
    "spectrum_vote",
    "neural_setshift",
    "retrieval_delta",
    "profile_delta",
    "all_jointmax",
    "all_ambiguous",
    "all_density",
    "all_source1",
    "all_source_mean",
    "all_fraction",
    "all_lead_max",
    "multi5_jointmax",
    "multi5_ambiguous",
    "multi5_density",
    "multi5_source1",
    "multi5_source_mean",
    "multi5_fraction",
    "multi5_lead_max",
    "target_rank",
    "target_peak",
    "target_peak_max",
    "target_peak_lift",
    "target_second",
    "target_ecfp",
    "target_ecfp_max",
    "target_broad",
    "target_narrow",
    "target_mid",
    "target_mid_lift",
    "target_mid_per",
    "target_hot",
    "target_fair",
    "target_many",
    "target_degree",
    "target_density",
    "target_nearestgap",
    "target_homogeneity",
    "target_panelratio",
    "target_sharedcount",
    "target_share",
    "cotest_max",
    "cotest_mix",
    "revtest_max",
    "revtest_mix",
    "cosine_max",
    "cosine_mix",
    "related_donors",
    "seq_mx",
    "seq_blend",
    "family_mx",
    "family_blend",
    "mf_mx",
    "mf_blend",
    "esm_mx",
    "esm_blend",
]


def encode_projection(embedding, mean, sd, rotation):
    """Standardise and rotate one frozen channel using training parameters.

    The dot product in the combined representation equals 44% original and
    56% transformed cosine similarity. Zero inputs signal missing data.
    """

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-12)

    x = np.asarray(embedding, dtype=np.float32)
    z = unit((x - mean) / (sd + sd.mean() * 0.055 + 1.0e-6))
    z *= np.any(x != 0, axis=1, keepdims=True)
    projected = unit(z @ rotation)
    return np.concatenate(
        [np.float32(0.44**0.5) * z, np.float32(0.56**0.5) * projected], axis=1
    )


def ligand_fields(ids, scores, memberships, label_counts, scaffold_ids):
    """Return features, validity and target assignments for six donor windows.

    The B x 6 x 24 ids are indices into the reference inventory. Scores have
    the same shape. Failed encoder lookups use a score of -2 for the entire
    window. Memberships has an additional K candidate dimension. Use one
    scaffold identifier per reference, with a unique value per acyclic row.
    """
    n, views, slots = ids.shape
    if (views, slots) != (6, 24) or scores.shape != ids.shape:
        raise ValueError("Expected six aligned windows of 24 ligand slots")
    if memberships.shape[:3] != ids.shape:
        raise ValueError("Mismatched donor and membership arrays")
    m = np.asarray(memberships, dtype=np.uint8)
    valid = scores > -1.0
    breadth = label_counts[ids]
    if np.any(breadth < 1):
        raise ValueError("Every selected donor requires a recorded target")
    families = scaffold_ids[ids]
    seen = []
    for source in range(views):
        hit = (ids.reshape(n, -1, 1) == ids[:, None, source, :]).any(-1)
        seen.append(hit.reshape(n, views, slots) * valid[:, source, :1, None])
    repeated = np.stack(seen, axis=-1).astype(np.float32)
    common = families[..., None] == families[:, :, None, :]
    previous = np.tril(np.ones((slots, slots), dtype=bool), k=-1)
    earlier = (common & previous).sum(-1)
    count = m.sum(-1)
    supported = m * valid[..., None]
    other_count = supported.sum((1, 2))[:, None, None, :] - 1.0
    shared = (supported * other_count).sum(-1) / np.maximum(1.0, count)
    raw = np.stack(
        np.broadcast_arrays(
            3.0 * scores,
            10.0 * (scores - scores[:, :, :1]),
            6.0 * (scores - scores[:, :, -1:]),
            -np.log(1.0 + np.arange(slots)),
            np.log(breadth),
            np.log1p(count),
            count / breadth,
            np.log1p(common.sum(-1)),
            np.log1p(earlier),
            np.log1p(shared),
            np.minimum(shared, 4.0),
            repeated.sum(-1),
        ),
        axis=-1,
    ).astype(np.float32)
    features = np.concatenate([raw, repeated], axis=-1)
    return (
        features.reshape(n, -1, 18),
        valid.reshape(n, -1),
        supported.reshape(n, -1, m.shape[-1]),
    )


def receiver_inputs(candidates, statistics):
    """Apply a stored training-fold normalisation to the ordered features."""
    import torch

    scale, mean, sd = statistics.unbind(0)
    value = candidates[..., COLUMNS.index("spectrum_vote")]
    prior = torch.log(value + 0.00005) - torch.log((1.0 - value).clamp_min(0.035))
    x = ((torch.asinh(candidates / scale) - mean) / sd).clamp(-6.0, 6.0)
    return x, prior


def transfer_order(
    target_ids,
    count,
    utility,
    ranking,
    specific,
    shared,
    *,
    admission=0.0,
    ordering=0.25,
    agreement=False,
):
    """Transfer trained ligand evidence onto the original mixed-catalogue output.

    Set admission to zero to keep all ten selected targets, or .25 to allow
    membership changes. In agreement mode the correction is the median of zero
    and the two requested score changes, calculated per candidate.
    """
    from .mixed_catalogue import choose, combine, normalize_expert

    if not 0.0 <= admission <= 1.0 or not 0.0 <= ordering <= 1.0:
        raise ValueError("Transfer weights must lie in [0, 1]")
    # combine() calibrates each raw head exactly once.
    heads = [count, utility, ranking]
    a = normalize_expert(specific)
    b = normalize_expert(shared)

    def update(ref, step):
        if step == 0.0:
            return ref
        if agreement:
            x, y = a - ref, b - ref
            supported = np.where(
                x * y > 0.0, np.sign(x) * np.minimum(np.abs(x), np.abs(y)), 0.0
            )
            return ref + step * supported
        return (1.0 - step) * ref + step * (0.5 * (a + b))

    first = combine(heads, (0.50, 0.20, 0.30))
    last = combine(heads, (0.20, 0.50, 0.30))
    return choose(target_ids, update(first, admission), update(last, ordering))
