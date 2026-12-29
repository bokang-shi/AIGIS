# Signed leader challenges and co-active companions

The [1.0.0 release](../../../../../docs/release-1.0.md) packages the seven registered fresh-input ranking sources in this directory. See [fresh H](FRESH_H.md) and [order inputs](RAW_H.md). The challenge, ablation and held-role studies below remain separate from the installed predictor.

These research operators consume forecasts from an existing model. They preserve Architecture v1.0 and do not change the released predictor. No assay records, fitted weights or query identifiers are bundled. The leader API needs NumPy and SciPy. The optional response model also needs PyTorch.

## Validated inputs

Supply integer matrices with ten distinct targets per row. Use zero-based **master addresses** in the original 2,637-wide index, restricted to the 2,117 supported proteins. Use a Boolean eligibility vector `enabled` of length *n*. Prepare the donor and query identity screens upstream. The archived 21,856-query development comparison allowed 18,323 later queries to change. One later identity alert and all 3,532 earlier orders stayed fixed. A new batch needs its own overlap and owner checks.

The five ordered inputs are `incumbent` (the mode's incoming ten), `base` (the earlier Independent menu), `gain` (predicted utility), `rank` (ordering head) and `sign` (response head). Load the signed counts using `signed_challenge22.load(path, sha256)`. Pass the exact digest of a trusted private release.

* **Independent Prediction** calls `signed_challenge22.independent(incumbent, base, gain, rank, sign, enabled, ledger, challenger, leader, native=native, utility=utility, chemistry=chemistry)`. Supply report and conditional-active logits from the combined and biological heads, in that order. The shapes are [n,10,2,2] for gain nominees and [n,1,2,2] for the incumbent leader. The combined rule includes a secondary decision using a native [n,72] slate, its utilities and seven aligned chemistry outputs per slot. Omit all three optional arguments for the primary rule only. The primary gate requires supporting historical comparisons, study and scaffold checks, specialist agreement and molecular evidence.
* **Joint Prediction** calls `signed_challenge22.joint(incumbent, base, gain, rank, sign, enabled, ledger, neighbors, owners, region)`. Supply row indices of twelve distinct other molecular owners in the same library. The standard rule needs at least four corroborating nominations, six response preferences and a one-sided historical sign threshold of .01. The exploratory `fraction=.25` needs three nominations. No donor outcomes from the submitted library are available to a peer.

Each call returns `.orders`, `.candidate` and `.changed`. A candidate becomes the leader only on changed rows. The sign tests are decision rules selected in development.

## Applying a decision

For the version without a response filter, pass `.orders` and `enabled` to `companions22.issue` with a table from `companions22.load(path, sha256)`. This preserves the leader and then places up to two qualifying partners, retaining the remaining distinct incumbents in order.

For the optional W filter, compute the leader decision on the untouched incumbent first. Independently call `signed_tail22.request(incumbent, registered_dominance, registered_dominance_native, enabled)` on that same incumbent. Use `score(request, packed, manifest, device="cpu")` with uint8 [n,5,256] fingerprints and ordered, trusted (path, SHA-256) pairs for the full, aligned, therapy and strict epoch-12 models. Call `assess(**vars(scores))` and `issue(request, decisions.any)` in that module. This version protects positions 1–5. Apply `signed_challenge22.apply_switch(filtered, decision.candidate, decision.changed)`, then companions. Use the original checkpoint format only with authenticated inputs.

## Rebuilding the companion table

`coactivity22.build(eligible, ligands, targets, signs, links)` accepts one resolved historical observation per ligand and compact target, signed +1 for active or −1 for measured weak. The caller removes conflicts, missing observations and forbidden aliases. `eligible` converts compact indices into master addresses. The seven compact similarity matrices are listed in `coactivity22.CHANNELS`. Persist the returned mapping with `numpy.savez_compressed(path, **result)`.

For a proposed partner, require at least three co-active ligands, a .50 lower fifth posterior percentile for co-activity among anchor actives, a .50 smoothed co-activity fraction in both directions, and .70 smoothed agreement among measured partners. The mean of the four sequence, domain and regional similarities must reach .75 and either the physical relation must exceed .50 or the sequence similarity must exceed .25. The builder reproduces both original ID and score arrays exactly. The identity-disjoint screen produced 93 links from 81 anchors, and excluding shared series produced 90 links from 77 anchors.

The historical development results for leader plus companions were MAP@10 .776792 Independent and .821524 Joint. With the W filter they were .776780 and .821516. Improvements cluster in a few series. These values do not certify arbitrary fresh-query performance or a 20,429-protein release.

## Optional 22-owner peer selection

[`atom_pair22.select`](atom_pair22.py) uses RDKit and accepts eligible SMILES, their owner IDs and one ordered representative index per owner. It returns the 22 nearest other owners as row addresses and sparse-set similarity values. Use these addresses only within the supplied library. It requires at least 23 eligible owners at that depth. It cannot construct identity screens from raw SMILES by itself.

This [alternative analysis](../../../evidence/ranking_followup/README.md) improved the development average while losing slightly outside three influential groups. The default peer definition is unchanged.

## Optional community admission

After building the full ten, call `community_admission22.issue` with the scored nominee panel and the fixed support arrays. The two decisions keep the first three ranks. The optional second pass protects the first five. It cannot create a nominee, score, or community posterior from a SMILES string. All row masks and parent-identity checks described above still apply. The [decision comparison](../../../evidence/ranking_admission/RELEASE.md) includes the original and the 22-neighbour references.
