# Learning a response correction against historical support

[Fixed design](NEST.md) · [Results](../../../../evidence/km_graph/exact/nest/README.md) · [Earlier untrained corrections](../votes/README.md)

This is a development-only sensitivity on the prior BindingDB and BioSNAP crossed tasks. It preserves the fixed high-level predictor and has no operation in the release software. It uses no auxiliary task supervision or reserved evaluations.

## Verify the package

Use Python 3.11 or later and LF checkout. From `research/phase22/studies/km_graph` run

```sh
python -B exact/votes/check_votes22.py public
python -B exact/nest/check_nest22.py public
```

The second checker reads 24 aggregate tables. It verifies the earlier reference cells, arithmetic of paired estimates, 24 omitted groups on each axis, conditional and overall pair-count reconstruction, and the three derived summaries. The broad multiplicity diagnostic includes 42 comparisons against the neural reference, six metrics and two tasks. These 504 nominal-width adjustments do not remove selection bias from previous development choices.

The additional `mechanism.tsv` diagnostic expands the three raw comparisons used to discuss sign assignment. For each reported contrast it recovers the paired standard error from the nominal interval width divided by 3.92. For a deliberately conservative sensitivity it uses a Bonferroni width for every contrast in both `comparisons.tsv` and `whole_contrasts.tsv`, including directions reported twice. The two tasks, two pooling rules, 648 rows and six metrics give 15,552 numerical estimates. The two-sided critical value is approximately 4.6566. This post hoc calculation addresses the number of published paired estimates within this experiment. It cannot account for choices among prior studies or sensitivity to training variation.

## Replay on an authorized worker

Use the historical environment and protected paths in [the preceding directions](../votes/README.md). Restore all earlier protected inputs and receipts including `votesA`, its scratch forecast files and `votesReadA`. Keep the previous outputs intact. In a compatible writable copy of the same layout with fresh `nestA` and `nestReadA` paths, run the following under a scheduled Linux CPU allocation. This version uses deterministic single-threaded BLAS and LightGBM and up to 20 parallel outer workers. Reduce `THREADS` if fewer cores are allocated.

```sh
set -eu
export PYTHONPATH="$PWD/exact/votes:$PWD/exact/shrink:$PWD/exact/rotations:$PWD/exact:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export THREADS=20 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
unset F5_REVIEW
tool=exact/nest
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
python -B "$tool/nest_jobs22.py" test "$1" "$2"
python -B "$tool/nest_jobs22.py" fit "$1" "$2"
python -B "$tool/nest_jobs22.py" read "$1" "$2" --fits "$3" "$4" --reference "$5" "$6"
python -B "$tool/check_nest22.py" private
```

The original run used the small `nest_after22.py` reader wrapper in a separate dependent CPU job. It checks a successful completion marker, the parent source receipt and final log entry, and matches both closed forecast hashes before calling the same `read` path. Direct replay above binds those two hashes from the public proof.

A matching completed role can be reused. Any mismatch with a recorded source, input, fitted model or forecast digest aborts verification. Preserve alternate numerical replays separately and check any drift before using them. Only the bound inputs can establish reproduction of these results. The synthetic checks alone establish the code path, assignment logic and absence of direct use of either receiving label vector.

## Model and split

For one of 16 outer roles, the omitted chemical cluster group and omitted receptor cluster group leave a 3 × 3 training grid. Inside that grid take one of its nine rectangles as the calibration example. Remove its entire row and column. The remaining four rectangles define the donor bank. Repeat nine times to get a feature matrix covering each outer training record exactly once. The features are constructed under omissions on both axes. At regression time assign the true training outcomes. Every positive–other comparison inside a conditional loss shares both the conditioning entity **and the inner rectangle**. The two inputs were calculated against the same donor bank.

Feature counts include both fixed geometries from the preceding experiment. A **protein donor** is a historical receptor panel, with comparisons made between its tested compounds. A **drug donor** reverses the roles.

| Feature set | Columns | Information used to construct the features |
|---|---:|---|
| `protein` | 4 | Local and broad observation proximity in both geometries for the protein direction |
| `exposure` | 48 | Both directions, degree, concentration and measured or sampled support, with response signs hidden |
| `history` | 80 | Exposure plus response frequencies, mixed-panel reliability and mixed-panel support |
| `ordinal` | 96 | History plus signed fractional ranks from the previous study |
| `response` | 112 | Ordinal plus two signed partner affinities, their difference and log ratio |
| `shuffle0` or `shuffle1` | 112 | Same design and training outcomes with independently reassigned donor signs in each direction |

The two signed affinities first average fourth-power similarity to the proposed partner over either response class within each mixed donor. They then average over donors with weights proportional to reliability times fourth-power similarity to the proposed conditioning entity. The log ratio adds 10⁻⁷ to each mass. Only a single proposed pair and its historical bank enter either affinity. Shuffling conserves the two class totals for the donor orientation under study, independently in each direction. It does not conserve both margins jointly.

For each feature set the **linear** learner uses training-only centring and scaling, clips at six standard deviations and divides by the square root of feature count. With an unpenalized intercept, fit the earlier pooled and conditional quadratic loss, ridge coefficient four. The **boost** learner uses the earlier 96-round, 12-leaf LightGBM design, with no stochastic feature or row subsampling. The pooled loss is logistic. The paired loss is logistic on the positive-minus-other margin, with equal influence per mixed group. The [fixed design](NEST.md) gives the axis weights. Both learners have the same features and restrictions. Take their simple average after applying a sigmoid to the boosted margins. This value is a ranking score.

## Reading the columns

- `mix_` averages the linear and boosted learner outputs. `linear_` and `boost_` keep one family. The two reassigned learners are averaged as `shuffle`.
- `lift` is the response score minus the history score. It splits exactly into `response_rank`, the ordinal minus history change, and `response_shape`, the response minus ordinal change. These are differences between separately fitted models. `assignment` removes the mean reassigned score. `frequency` subtracts exposure from history.
- `add_` adds one quarter of its named score to the Phase XX anchor. The primary correction is `add_mix_lift`. The three previous reference corrections carry their original names, `add_rank`, `add_increment_projected` and `add_protein_support`.
- `summary.tsv` averages metrics inside each rectangle and then across assignments. `whole.tsv` averages six forecasts per pair first and then scores the entire table. `reversals.tsv` decomposes the former AUROC changes by shared partner, with ties worth half. `agreement.tsv` concerns repeated pair appearances where two fitted raw scores agree or disagree. Its comparison order is given by `mode`, with `left` the first score and `right` the second.
- `eligibility.tsv` checks the size of the nine inner donor banks, every outer role’s holdout volume and the number of training comparisons used by the conditional objectives. `support.tsv` instead counts held comparisons. Do not add these denominators or interpret repeated pair appearances as independent records.

The reader authenticates the prior controls, records every forecast digest before scoring, independently recomputes all nine inner feature matrices and the complete outer features, and restores both learner families from disk for every eligible rectangle. It checks that each restored score vector has the same digest as the issued one. Seven additional archived controls are retained internally for the earlier cycle checks. The score table therefore reports 82 approaches out of 89 locked columns.
