# Phase XXII study 7 source archive

This snapshot accompanies [Measured selectivity beyond the candidate panel](../../../evidence/ranking_selectivity/RELEASE.md). The study was run on historical development data. It does not change the default predictor.

## Public verification

Run `python -B verify.py` here using Python 3.11 or newer. With a separate evidence directory, supply its path as the only argument. The verifier uses the standard library. It validates the 63 source files, compiles their text without importing it, verifies all ten aggregate tables and recomputes selected contrasts, including the estimate after excluding the three groups with the largest positive effects.

`index.json` records both public and original source hashes. Of the 63 files, 61 preserve the original bytes. Two operational changes remove workstation assumptions. The public `vault.py` requires an explicit `AIGIS_PRIVATE` root and accepts `AIGIS_CAMPAIGN_SOURCE`. The public `fragment_fit22.py` retains a pause file and memory guard, with the local interactive application check removed. The mathematical code is unchanged. A new fit records the hashes of the files it actually used. Analysis of the original signed private records requires the original loader and guard. Archived hashes should never be edited to match a different version.

## Scientific reading order

1. `source/extended_labels22.py` and `source/extended_cut22.py` build the signed and unsigned supervision and enforce one retained representative per chemical component. `extended_query22.py`, `extended_atoms22.py`, `extended_dates22.py`, `extended_firewall22.py` and `extended_calendar22.py` document the expanded identity and date checks.
2. `fragment_net22.MolecularEncoder` performs directed bond message passing. `extended_net22.Report` consumes these representations and calculates separate activity and exposure evidence. `extended_fit22.py` defines the aligned and protein-removed refits. `extended_period22.py` defines the date sensitivity.
3. `extended_window22.py` freezes unsigned measurement keys. `extended_replay22.py` scores all keys with the final fitted checkpoints. `extended_response22.py` replays the historical non-graph specialists. `extended_blindread22.py` restores the signs for evaluation. `extended_strata22.py` tests whether the score distinguishes the two possible directions within an unordered receptor pair.
4. `contact22.py` and `contact_scale22.py` define the cross-attention controls. `geo_net22.py` and `geom_fit22.py` define the spatial comparisons. `extended_prestige22.py` and `geo_read22.py` report the fixed probe panels.
5. `evidence_v7_22.py` consolidates approved private study records into the public aggregate tables. The included sibling modules implement shared feature readers, checks and controls from the original development programme.

## Reproduction boundary

The public check verifies the release and its arithmetic. Regenerating individual predictions requires the approved historical datasets, identity mappings, frozen proposal arrays, protein embeddings, fitted checkpoints, raw inputs and phase-specific workspace. None are bundled here. The specialist and geometry checks also depend on earlier signed forecasts. Original training used PyTorch, NumPy, SciPy and psutil, with RDKit for structure processing. Accelerator kernels can differ slightly from the float32 replay. Separate counts for this difference are in [models.tsv](../../../evidence/ranking_selectivity/models.tsv).

These modules retain their original local imports and job interfaces. For an authorised research workspace, place `source` on the Python import path and set `AIGIS_PRIVATE` to the corresponding data root. `RANKING22_OUTPUT` selects an isolated research output directory. Cluster scripts require the original staged source and data variables. This archive is separate from the installed inference package. Importing or running every script is unnecessary for aggregate verification.

The distributed probe table marks missing statistics with NA. The verifier checks this file and regenerates its original digest with blank cells.
