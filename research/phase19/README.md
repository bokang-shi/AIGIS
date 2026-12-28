# AIGIS · Phase XIX research snapshot

Use this directory to audit the original comparison, study the ranking code and run the optional [measured-response model](response/README.md) with authorised assets. It inherits the [Phase XVIII research tree](../phase18/README.md). The production package, its CLI and recovery snapshot have separate release histories.

## Which forecasts are being compared?

The original development bank contains 21,856 queries, with 18,164 positive queries. Earlier and later supplies have 3,532 and 18,324 rows. A 2,637-column legacy index has 2,117 eligible targets. Only the eligibility mask defines valid outputs. This differs from the separate reviewed-human axis of 20,429 proteins.

| Strategy | Configuration in the registry | MAP@10 | Active first | Weak first | Active in ten | Weak in ten |
|---|---|---:|---:|---:|---:|---:|
| Independent Prediction | registered_dominance | .769205 | 13,375 | 1,466 | 19,564 | 7,879 |
| Independent Prediction | registered_dominance_admitted | .769095 | 13,375 | 1,466 | 19,548 | 7,662 |
| Independent Prediction | registered_dominance_native | .769004 | 13,375 | 1,466 | 19,533 | 7,548 |
| Joint Prediction | previous_prefix | .810010 | 14,301 | 1,642 | 20,222 | 8,543 |
| Joint Prediction | confirmed_prefix | .810313 | 14,311 | 1,642 | 20,222 | 8,543 |
| Joint Prediction | old_union | .810449 | 14,315 | 1,673 | 20,219 | 8,540 |

Each average precision sums precisions at recorded active ranks through ten and divides by the query's **full** active count. MAP averages over positive queries. Counts cover the entire supply, including queries with weak evidence alone. A missing label contributes neither an active nor a measured weak count. A measured weak record is assay-specific.

* The admitted policy removes 217 net weak returns at a net cost of 16 active returns relative to the first Independent row. The first five ranks agree exactly. The native suffix names a historical restriction. It says nothing about raw-input reproducibility.
* The protected Joint row is a sensible starting point. The confirmed rule gained ten leaders at the same weak-first count. Rebuilding the library without a single influential 457-member series reduced the protected result to .800095 on 17,707 positives. Small, mixed and conflicting supplies need separate checks. The Joint studies are custom library experiments.
* Results are development measurements reconstructed from stored forecasts. Some upstream local coefficients were selected using the full development labels. Fold exclusions at individual stages do not confer independence on the combined model. A matching digest establishes the identity of an archived ranking. Raw-molecule reconstruction and assessment with strictly trained components require separate tests.

## Reproduction

From the repository root with Python 3.11 or later, run the source check. Add NumPy and threadpoolctl for the ordering tests. The last command additionally requires permission to use both private development stores.

```sh
python research/phase19/verify.py
python research/phase19/independent/tournament19.py
python research/phase19/verify.py --benchmark "$DEVELOPMENT_BANK" --results "$PHASE19_RESULTS"
```

[original.json](config/original.json) fixes the seven relative input names, bank hash, complete ordered little-endian int16 digests and metric expectations. The verifier reconstructs four later-block updates before scoring, checks all 218,560 slots per policy and rejects unexpected inputs. It issues no forecasts. [source.json](config/source.json) covers the included programs and machine-readable records except itself. Use a versioned checkout with LF line endings.

### Source map

| Directory | Responsibility | Required assets |
|---|---|---|
| [independent](independent/) | Molecular packets, registered competition, admission, ordering and earlier-block policy | Compatible upstream encoders, historical release bundles and fitted heads |
| [joint](joint/) | Supplied-library graphs, peer selection, ballots and protected ordering | Compatible molecular packets, weights and supplied peers |
| [series](series/) | Chronological scoring, support and historical neighbourhoods | Cutoff-specific banks, approved evidence updates and fitted policies |
| [response](response/) | Standalone assay-response margins from SMILES | Twelve checked weights and a 2,607-accession axis |

The original ranking modules retain release-specific imports and resource checks for traceability. The complete signed historical runtime includes earlier revisions and private resources beyond this snapshot. The entry points above and the response interface have their own smaller dependencies. The repository contains no private training data, bank, predictions or model weights.

### Competitive comparisons

[The 23 historical deficits](config/deficits.json) retain panel, unit, metric direction, comparator, previous result, compatible follow-up where available and paired interval where recorded. Three follow-up point estimates were favourable, sixteen remained behind and four had no compatible update. Only the sampled AP result against SwissTargetPrediction 2014 had a favourable interval wholly above zero. Revisiting the earlier losses selectively does not update the historical 448 wins, nine ties and 23 losses across 480 rows. Training resources differ across methods. Reserved evaluations remain closed.
