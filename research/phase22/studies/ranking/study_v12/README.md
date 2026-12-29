# Phase XXII ordering and receptor correspondence

29 December 2026 · Original development benchmark · Architecture v1.0

The two ordering rules below change positions 2–10. They preserve the leader, every top-ten member and the order of unsupported slots. The four later roles cover 18,323 eligible queries. The 3,532 earlier queries and the protected later query remain unchanged. There are 21,856 queries in total, with MAP@10 averaged over 18,164 positive queries.

| Prior route | Final relation features | Prior MAP | Revised MAP | Change | 95% clustered interval for change | Active / weak change at three |
|---|---|---:|---:|---:|---:|---:|
| Independent count | Aligned | .776922 | .777951 | +.001029 | +.000368 to +.001691 | +78 / +228 |
| Independent count with polarity | Aligned | .778496 | .779525 | +.001029 | +.000368 to +.001691 | +78 / +228 |
| Independent count with polarity | Reassigned | .778496 | .779306 | +.000810 | +.000133 to +.001488 | +52 / +230 |
| Independent count with polarity | Omitted | .778496 | .779353 | +.000858 | +.000200 to +.001515 | +73 / +224 |
| Joint observed | Aligned | .822220 | .822916 | +.000697 | −.000237 to +.001630 | +64 / +160 |
| Joint observed with polarity | Aligned | .823596 | .824292 | +.000697 | −.000237 to +.001630 | +64 / +161 |
| Joint observed with polarity | Reassigned | .823596 | .824011 | +.000416 | −.000594 to +.001425 | +51 / +181 |
| Joint observed with polarity | Omitted | .823596 | .824526 | +.000930 | +.000034 to +.001825 | +68 / +200 |

The Independent and Joint numerical leaders here are `top03` and `ctrlF`. Both improve MAP in all four later roles. After excluding groups 2, 7, 27 and 78, changes are +.001497 and +.001399 over 14,083 eligible positive queries. Removing groups containing a later P10721 active leaves +.001300 and +.001198 over 14,385. Among 2,278 multi-active later queries the corresponding changes are +.003095 and +.004370. Active-versus-weak preference changes by −.000250 and +.000390.

These gains come with more measured weak entries in the first three positions. The optional polarity intervention remains a separate, concentrated development finding. Conditional removal or reassignment affects only a final set of direct receptor relations. Earlier nominations, historical molecular experts, measured activity and assay channels remain fixed. The ordering comparisons cannot establish a complete biology-off effect.

## Design

The candidates carry predictions of activity, assay coverage and conditional sign from omitted roles. For each outer role, training predictions come from fits also excluding the receiving inner role. The nine historical graph experts contribute only their autonomous 24 nominations. The 26-member candidate panel protects the first twelve native proposals. Joint Prediction also receives peer messages, always excluding the molecular owner. The same panel, training rows and target addresses are used for the aligned, reassigned and omitted fits.

Each study fits eight LightGBM objectives per role. The Independent ordering uses the exact AP-swap objective with greater cost for placing a measured weak above a measured active. Joint uses the ordinal objective. For a represented incumbent in one-based position r, the new score is minus log(r) plus 0.30 times the Independent raw score or 0.60 times the Joint raw score. Leaders are frozen before sorting. Other weights, experimental admissions and leadership changes are included in the complete ledger.

These are archival development results. Repeated model and rule selection took place on this benchmark. Intervals use paired chemical-group errors for the displayed fixed rules, without a correction for model search. The design holds the fitted prediction pipeline fixed and does not resample entire libraries. The full differences from Phase XX are +.008087 and +.013210, with intervals crossing zero for both. The primary evidence for this iteration is the matched incremental comparison.

## Verification

From this directory run `python verify.py` with sibling study directories 7–11 and the [aggregate tables](../../../evidence/ranking_context/) in place. The offline verifier checks 67 source hashes, source syntax, all six tables and their internal arithmetic. Private predictions, training files and model weights are represented by digests. The verifier does not rerun private training.

The index identifies which earlier bundle supplies each source file. The replay order is `corroborate_export22.py`, `corroborate_material22.py`, `corroborate_fit22.py`, `corroborate_read22.py`, `corroborate_grade22.py`, then `evidence_v12_22.py`. The private research environment supplies the original role packets and signed model forecasts. The six fitting runs, their roles and settings are recorded in `evidence.json`. Its inputs are paths relative to the private ranking root.

The `focus` column in `orders.tsv` marks the common rule for each route. The ledger contains 1,200 forecast variants across twelve route comparisons, including sensitivity checks. These are related decisions and do not constitute 1,200 independent tests. The public research packet changes no production predictions and uses no reserved evaluations.
