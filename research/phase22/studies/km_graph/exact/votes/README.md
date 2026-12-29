# Conditional rank transport

[Design](VOTES.md) · [Results and scope](../../../../evidence/km_graph/exact/votes/README.md) · [Earlier matched controls](../shrink/README.md)

This experimental reader uses the same six historical double exclusions and the same Phase XX anchors as the preceding regularization study. It asks whether a comparison of partners within a historical panel can improve ranking in a new panel of a new entity. The scores are uncalibrated corrections. They do not define probability thresholds, an independent evaluation or a release route.

## Check the public evidence

Use Python 3.11 or later and LF file endings. From `research/phase22/studies/km_graph` run

```sh
python -B exact/shrink/check_shrink22.py public
python -B exact/votes/check_votes22.py public
```

The second script checks all 24 aggregate tables, recomputes the 468-row family sensitivity, verifies the reference scores, checks the omitted partitions and confirms the decomposition of the AUROC changes. It binds the exact earlier source and summaries through `evidence.json`. No private observations are needed.

## Restore the scientific calculation

Use the same authorized Linux CPU environment, protected path bindings, data and earlier outputs as [the matched-control instructions](../shrink/README.md). Restore the `shrinkA` and `shrinkReadA` trees, including all earlier protected receipts and scratch predictions in their original relative paths. Compute only inside an allocated job, on a writable copy with fresh `votesA` and `votesReadA` destinations. No GPU is necessary. From the same directory as above, set the private bindings inherited from the earlier studies, then run

```sh
set -eu
export PYTHONPATH="$PWD/exact/shrink:$PWD/exact/rotations:$PWD/exact:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export THREADS=20 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW
tool=exact/votes
pins=$(python -B -c '
import json, sys
entries = json.load(open(sys.argv[1]))["review"]
for lookup in (lambda row: row["earlier"]["source"],
               lambda row: row["fit"],
               lambda row: row["earlier"]["report"]):
    print(*(lookup(entries[key]) for key in ("bindingdb","biosnap")))
' "$tool/evidence.json")
set -- $pins
test "$#" -eq 6
python -B "$tool/votes_jobs22.py" test "$1" "$2"
python -B "$tool/votes_jobs22.py" fit "$1" "$2"
python -B "$tool/votes_jobs22.py" read "$1" "$2" --votes "$3" "$4" --reference "$5" "$6"
python -B "$tool/check_votes22.py" private
```

Use at most as many threads as the job grant. The original schedule used 20 CPU workers in each stage, with one BLAS thread per process. The software also accepts a smaller worker count. Each panel runs in sequence. Keep the outer fit receipt immutable. A repeated fit verifies and skips every signed completed role. A different source hash, mismatched inputs or altered protected model causes a failure. Reproduction on a different numerical stack may produce different bytes. Keep that run separate, audit its numerical differences and do not replace the issued signatures.

The synthetic test checks the exact pair meaning of a rank vote, tie handling, deterministic within-donor permutations, singleton and repeat invariance, model save, restart and inversion of all receiving labels. The protected reader verifies training and held row indices for every role, confirms cluster and identity omissions on both axes, reconstructs all 96 raw channels per role, and checks their hashes before computing comparative summaries. The prior neural model is used only on the same omitted rows. The role model saves its historical indices, signs, assignments and weights. It requires the earlier fixed chemical and protein similarity banks for scoring. No historical response rows are in the public packet.

## Check the ordinal calculation by hand

Suppose one historical protein has positive partners at chemical similarities 0.30 and 0.90 to a query, and weak partners at 0.10 and 0.30. The four positive–weak comparisons give three wins and one tie. The centred vote is (3 + 0.5)/4 − 0.5 = 0.375. Equivalently the mean ranks are 3.25 and 1.75, giving (3.25 − 1.75)/4 = 0.375. Both responses occur twice, so h = 4 and reliability is 0.5. The same tie convention applies when ranking proteins within a drug.

For panels with a and b partners of the two classes and n = a + b, write W for the number of wins plus half the number of ties. Positive rank sum is W + a(a + 1)/2. Substituting the total rank sum n(n + 1)/2 into the difference of within-class mean ranks yields n × (W/(ab) − 1/2). This is why ordinary fractional ranks recover the exhaustive pair vote without materialising a quadratic list for every new query.

## Interpret the score names

A donor panel defines a historical entity and its observed partners. In `protein_rank` the donors are historical proteins and the partners ranked inside each donor are compounds. In `drug_rank` these roles are reversed. The broad subtraction uses all mixed donor entities on the same side with weight proportional to their reliability. It holds the proposed partner fixed. Consequently the protein-donor broad term is a function of the compound alone, and the drug-donor broad term is a function of the protein alone. The expected effect on within-partner order follows from this identity.

- `rank` averages the two centred ordinal signals. `close` uses cubic fractional ranks and `metric` uses the original similarity scale.
- `support` uses similarity to measured or sampled records, with no sign and no mixed-panel requirement. Its broad and local estimates are matched to this support-only definition. `overlay` blends the centred ordinal and support signals equally.
- `near` retains all of the local signal and `broad` retains the subtracted component alone. `static` and `relative` keep one of the two fixed geometry definitions.
- `shuffle` averages the eight independent within-donor reassignment scores. `add_shuffle0` through `add_shuffle7` expose those controls separately. They test response matching inside one historical panel at a time, not the joint conservation of all node margins.
- The `add_` prefix adds a quarter of the named correction to the reference. `unit_rank` adds the entire ordinal correction. The two previously issued `add_functional` and `add_increment_projected` scores are restored exactly.

The primary use test was fixed before reading the new predictions. Interpretation remains exploratory because the records have informed earlier development choices. Count all 39 correction scores, six metrics and two cohorts in the family sensitivity. These 468 comparisons exclude the raw diagnostics and earlier research decisions. No interval undoes selection on the development data.

## Read the opportunity accounting

`reversals.tsv` reports the ordinal changes on positive–other decisions relative to the Phase XX anchor. Each existing rectangle contributes one AUROC difference. For each correction the three `pooled_share` entries add to that difference averaged over the 96 rectangles. The columns `corrected` and `lost` count decisions with a half for a tie transition. Those counts sum over repeated appearances. They cannot be divided by the number of distinct input records to estimate an accuracy gain.

`concordance.tsv` compares the sign of each raw ordinal decision with the raw observation-only decision. `agreement.tsv` summarises the 36 partitions by task, donor direction, common endpoint and vote agreement. It excludes tied votes when computing agreement and disagreement proportions, with ties retained in each coverage denominator. Its denominators are pair appearances, so especially large panels and repeated pairs carry more weight than in the primary conditional metric. The neural reference decisions are compared within the same subsets. The names describe comparisons, not a new application model.

The `summary.tsv` block scores 68 approaches, including 39 increments to the common anchor. The seven earlier prediction columns retained for control assertions do not inflate that count. The compact receipt records 75 authenticated columns in total. No averaging of forecast values across different assignment seeds enters the primary comparisons. `whole.tsv` uses the other aggregation, averaging each pair’s six held scores first and evaluating the complete panel once.
