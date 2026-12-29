# Target-specific weak-risk calibration on the v14 orders

29 December 2026 · Development calibration · Independent and Joint Prediction

The calibration estimates three quantities at each of the ten existing target addresses. The `active` and `weak` fields estimate the probability of a measured active or measured weak response in the available historical lists. Unknowns count as neither. A third estimate, `preference`, uses the active indicator divided by the query's total number of measured actives across eligible targets. It approximates average-precision credit before interactions with other ranks. The field name is distinct from the reported active-versus-weak choice metric.

## Historical forecasts and role separation

The three input networks are the common model at epoch 19, the deeper conditional model at epoch 23 and the paired chemistry model at epoch 19, in that order. They use the disjoint historical donor pool of 934,782 molecules, 1,913,005 records and 536,198 quantified records. Donor and input identifiers appear as hashes in `fits.tsv`. The donor pool includes 59,523 records without signs. None is labelled a measured weak response by default. The frozen v14 nominee lists are a separate input.

Each of the four development roles inherited its previously held-out list of candidates. Calibration splits each role into five parts by whole chemical group, with no shared molecular owners or groups between a fit and its held partition. Independent and Joint positions have distinct calibrations. There are forty calibrations altogether. Group identifiers and molecular identities serve only for splitting and addressing. The calibration can learn from measurement outcomes of other development examples in the same role. This makes the results exploratory and differentiates them from the earlier-only response models. The v14 policies and response heads also reflect earlier development choices.

The model applies ridge-penalized logistic regression to scores, dose, response disagreement, rank and simple within-list contrasts. It gives an example from a group of size N relative weight N raised to −0.23 within its fit, normalized to mean one. The three margins receive separate regressions. `partitions.tsv` records counts, fit and held row digests, coefficient and standardization digests. `evidence.json` contains the registered score packet and per-array digests. That packet carries no measurement outcomes.

## What the application changes

The original panel has 21,856 queries, 18,164 with measured activity and 6,481 with both active and weak responses. Only the 18,323 eligible later lists can change. Earlier queries and the single protected later record are unchanged. All direct exchange policies preserve first place and complete membership. Their main trade-off is between active and weak recovery among the first three proteins.

| Direct policy | MAP@10 | Δactive / Δweak at 3 | Δmeasured preference |
|---|---:|---:|---:|
| Independent, v14 | .779861 | 0 / 0 | 0 |
| Independent, standard | .779323 | −57 / −375 | +.000219 |
| Independent, limited minimal3 | .779862 | 0 / −60 | −.000051 |
| Joint, v14 | .824970 | 0 / 0 | 0 |
| Joint, standard | .824316 | −74 / −396 | +.000476 |
| Joint, limited reciprocal | .824980 | 0 / −26 | −.000039 |

The standard intervention reduced weak contacts at a measurable cost in early active return. The limited examples were selected after inspecting development outcomes. Their MAP differences are extremely small. Independent evidence is needed before deployment. Further use of the calibration to **veto a different intervention** constitutes a separate study.

Read `orders.tsv` for all 60 placements and `effects.tsv` for aggregate and by-role changes. The paired intervals use chemical-group clustering and are conditional on the fitted forecasts. Counts use net change in contacts and rates use the relevant eligible-query denominator. The table records gross gains and losses separately.

## Reproduction

From the ranking studies directory run `python study_v19/verify.py`. Earlier source indices and hashes are part of the record. Forecast regeneration requires the private development data and checkpoints bound in the manifests. Assemble the study source files at their module-relative paths. The private order projection is `conditioned_orders22.py common conditional paired`. The three subsequent steps are `conditional_risk_fit22.py prior`, `conditional_risk_read22.py prior` and `conditional_precision22.py prior` under Python. The portable module `conditional_risk22.py` consumes only response heads, calibration constants and prior orders at application time. `conditional_exchange22.py` supplies the additional limited policies. For a different current order, use matching protein identifiers and retain the current order wherever membership differs. Never adapt or assess a held row with coefficients from a partition that included it.
