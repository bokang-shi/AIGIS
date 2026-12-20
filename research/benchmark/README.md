# What the two Phase XV scores measure

These are saved research results, with a separate software replay below. The two populations differ. [Machine-readable results](results.json) contain the original precision of the aggregate metrics and the selected comparison rows. Per-query predictions and assay labels stay in the private research archive.

## Public ChEMBL 36 replay

All rows use the same 2,117 eligible human proteins, ten predictions per molecule and recorded positives on the same assay reference. Of 107,869 molecules, 80,526 had one or more recorded active targets. They contributed 109,324 active pairs. PPB3 and PPB4 use archived outputs from the released models. Their training resources differ from AIGIS. This is a shared scoring protocol, distinct from the 100 FDA drug benchmark.

| Model | MAP@10 | Hit@1 | Recall@10 | Active pairs found |
|---|---:|---:|---:|---:|
| PPB4 maximum | 0.50502 | 0.47562 | 0.62148 | 68,375 |
| PPB3 maximum | 0.51555 | 0.49069 | 0.62271 | 69,179 |
| PPB3 mean | 0.52852 | 0.50731 | 0.62935 | 70,055 |
| AIGIS RC6 replay | 0.59096 | 0.54870 | 0.72119 | 79,032 |
| Expanded General | 0.63352 | 0.58228 | 0.77144 | 85,036 |
| Broad | 0.67039 | 0.65580 | 0.75064 | 82,776 |
| Phase XIV swap | 0.70437 | 0.66437 | 0.80974 | 88,625 |
| Phase XV flagship | 0.70631 | 0.66477 | 0.82321 | 90,059 |
| Phase XV first stage | 0.71347 | 0.67572 | 0.82245 | 90,085 |
| Phase XV uniform | 0.71369 | 0.67490 | 0.82407 | 90,163 |
| **Phase XV leader** | **0.71464** | **0.67596** | **0.82387** | **90,192** |

The designated primary was `co_dp`, recorded as `flagship` in the replay. Of the frozen Phase XV alternatives, `leader` achieved the highest observed MAP. It put a recorded active target first for 67.60% of active-bearing queries. It recovered 1,567 more recorded active pairs than Phase XIV swap and gained 1.03 percentage points in MAP. The uniform variant had slightly higher mean recall. Against the released PPB3 mean, the observed MAP difference was 18.61 points. This comparison cannot separate differences in training coverage from differences in the algorithms.

Among 5,221 queries with nearest benchmark ECFP4096 similarity below 0.35, MAP rose from 0.45921 for swap to 0.48409 for leader. This distance measure belongs to the benchmark. The predictor uses its own five 2,048-bit views.

## Grouped development assessment

The four held-out folds contained 5,465, 5,465, 5,463 and 5,463 molecules. The 21,856 development queries consist of 15,126 late-source queries, 3,198 article queries and 3,532 earlier ChEMBL 34 queries. Ranking metrics cover 18,164 active-bearing molecules with 23,253 active pairs. Weak counts average over all queries.

| Method | MAP@10 | Hit@1 | Recall@10 | Active pairs found | Weak pairs/query |
|---|---:|---:|---:|---:|---:|
| Leader | 0.68850 | 0.64303 | 0.81174 | 18,481 | 0.35350 |
| Co-DP | 0.70208 | 0.65729 | 0.81571 | 18,585 | 0.34993 |
| Neighbour control | 0.73816 | 0.69731 | 0.84381 | 19,180 | 0.35070 |
| **Specific witness** | **0.74279** | **0.70309** | **0.84729** | **19,249** | **0.35318** |

The dose-matched neighbour control (`dev_performance_oof`) has access to the same measured history. Most of the improvement over leader came from using that additional evidence. The candidate-specific policy added 0.46 percentage points of MAP, 0.58 points of Hit@1 and 69 active pairs over the control. It also returned about 0.0025 more weak pairs per query. Both use the count-weighted dose comparison on the 18,324 historical rows. The earlier 3,532 rows retain their preceding order.

The new inference fit reuses the full development history. It has no independent score yet. The reserved and temporal sets played no role in this integration.

## Metric definitions

For each molecule with a recorded active target, mark which predictions hit one. At each such rank through ten, calculate precision up to that rank. Sum these precisions and divide by **all** active targets for that molecule, even when there are more than ten. MAP@10 averages that result across molecules. Hit@1 is the fraction whose first prediction is active. Recall@10 averages each molecule's recovered fraction. A pooled count of recovered pairs weights multi-target molecules differently.

For example, a molecule with three known actives at ranks 1, 4 and 16 contributes (1 + 2/4)/3 = 0.50 to MAP@10, 1 to Hit@1 and 2/3 to Recall@10. Missing records receive no retrieval credit. Only explicit weak records enter the weak count.

## Reproduction

Use an N × 10 integer NumPy file of zero-based protein positions and an N × T binary SciPy sparse matrix. Align molecule rows and target indices before scoring. Exclude ineligible targets when constructing these inputs.

```bash
python research/benchmark/score_top10.py "$RANKINGS" "$ACTIVE"
```

The optional archived parity test requires the original private public-replay banks in addition to the inference resources. It uses stored parent and molecular outputs and ligand hits, then reruns proposal, scoring and ranking for the first 448 molecules. It does not open query activity labels or re-evaluate the 107,869 molecules.

```bash
python research/benchmark/check_public_stack.py "$AIGIS_ROOT" --n 448 --threads 3
```

The integration check reproduced 39,727 candidate rows and all 4,480 ordered positions for each of `leader` and `no_pair` (the stage before the local response correction). Maximum first-stage score difference was 9.54 × 10⁻⁷. On development data the separate [stack check](../check_stack.py) matched 1,938,245 candidate rows and both complete sets of 21,856 pre-correction rankings. The [witness replay](../witness/replay.py) reproduced all 21,856 final rankings, including all 18,324 quantitative reorderings. These are checks on historical computations. Fresh SMILES inference uses the full-history fit.
