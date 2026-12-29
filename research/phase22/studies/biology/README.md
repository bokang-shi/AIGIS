# Historical chemistry, receptor relationships and Joint Prediction

[Read the quantitative findings](../../evidence/biology/README.md). To check the exported aggregates from the project root, run

```sh
python research/phase22/studies/biology/check.py
```

The checker uses the Python standard library. It verifies hashes and counts, contrasts between molecular and peer scores, all three-factor allocations, and the signed hit and MAP totals reconstructed from every target partition. It requires neither a model nor any private label.

## Experimental protocol

- [Molecular intervention](PROTOCOL.md) covers direct target-specific chemical history, mixed biological, functional, structural and response graphs and reassignments before refitting. A fixed draw of unreported pairs supplements all measured outcomes in training. Every receptor still competes at inference.
- [Peer intervention](PEER.md) changes all three information sources independently. Each role's chemistry-only learner and nine variants were trained on eligible historical contact rows. The original structural neighbourhood was frozen. Contact estimates use reciprocal exclusion by molecule owner.
- [Response forecasts](SIGN.md) and [replacement tests](REJECTION.md) distinguish selective utility, unreported outcomes, ordering, admission and swaps on archived lists. The `raw` or `later` scope uses 18,323 queries. Rows marked `ind` and `joint` use carried-forward baselines on the 21,856-query historical benchmark. Its 18,164 positives define the MAP denominator. The underlying changes come only from the mutable 18,323.
- [Pair analysis](SLICES.md) uses one count per unique measured query and target. A response is mixed when its documents or assay endpoints disagree on the category. Active and weak pairs have separate denominators. The panel breadth index is the squared sum of absolute off-diagonal assay similarities divided by their sum of squares.
- [Conditional transport](CONDITIONAL.md) repeats the whole and partitioned libraries with signed molecular responses. Pair-level claims remain separate from the conditional transport search.

## Reproduction in the authorised environment

The [first recipe manifest](recipes.json) and [follow-up recipe manifest](signed.json) record module hashes, historical resource settings, ordered arguments and dependency labels. The program identifiers are the first 16 hexadecimal digits of the SHA-256 of the private release inventory. Each run was sent as an immutable source directory. Code in this folder uses the sibling `native`, `joint` and `ops` directories. Historical modules are loaded from content-checked releases. Large input banks, trained models, molecular addresses and detailed logs are private.

Use the recorded Python 3.11 worker with NumPy, SciPy, LightGBM and threadpoolctl on a scheduled Linux CPU node. The `gpu` environment name selects the library installation. All of these jobs set `CUDA_VISIBLE_DEVICES=-1`. Set `XXII` to the persistent study root, `SCR` to the regenerable working root and `XX`, `XX_SCR`, `XVIII`, `XIX`, `BIO` and `BEN` to the corresponding historical run, representation and development roots. Use the original approved private launch environment for their transitive imports. Set `THREADS`, `REL` and the worker slot from the relevant recipe. Code reads the native job identifier for private provenance.

1. To inspect the existing record, use `$XXII/results/attribution` and `$XXII/models/attribution`. An initial study matrix is held under `$SCR/attribution`. The sealed orders and model digests in the table receipts are sufficient to identify the original trials.
2. For a clean reconstruction use a separate writable root and the corrected staging modules in the regeneration section. The original bFrameA and bGramA jobs stopped before sealing. bFrameB verified the existing molecular cache. bGramB produced the receptor bank. Avoid running the recovery paths over a completed copy. Verify the ordered index and content before accepting any new digest.
3. Use bM00, bM01, bM02 and bM05 for the direct and initial receptor fits. Use bGridA to fit the other 50 conditions and bSurveyA to check complete forecasts. The control forecasts for direct, biology, reassignment, assay and combined history also reproduce the older scores.
4. For peer exchange use bEdgesA and bCurrentA. An obsolete 96-owner split was one query short in role 3. The first joint run stopped on the membership check. Corrected exchange uses the current jCrossB owner and library assignments. bJoinB may reuse a prior packet only when the contact hashes and **all** arrays agree. With no previous packets, the same entry point executes each layout from scratch. bJReadB checks the full 18,323-member roster, each role and the repeated Independent orders before grading.
5. Run bS00 through bS08 plus bS27, bS28, bS36, bS37, bS39 and bS49 for the added objectives. The four issue jobs, two selection jobs and the two admission jobs are listed separately. bSlicesA consumes already sealed orders. bSignJA supplies bSignRA with all response-aware peer policies.

6. Follow [competition.json](competition.json) in the order bViewsA, bCompA, bPostA and bCReadA. The [all-target protocol](TOURNAMENT.md) describes 240 fits, inverse-weighted competing negatives and joint mixing. The exact first and second loss derivatives can be checked with contest_loss22.py.

The public release always exposes the validated inference paths. These development interventions require their own data and never enable a new installed model.
