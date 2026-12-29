# Follow-up to the 23 historical deficits

Start with [the Phase XX follow-up](../../../phase20/competition/RECORD.md). It revisited exactly 23 rows from an older 480-row comparison. Each row specifies a population, competitor and metric. Multiple rows can share molecules, receptors, predictions or the same training data. Count one direction per row, preserve ties and separate unavailable comparisons. Never extrapolate this follow-up to the other 457 rows.

| Rule | AIGIS higher utility | Equal | Comparator higher utility | Closed |
|---|---:|---:|---:|---:|
| Phase XX checkpoint | 10 | 1 | 10 | 2 |
| [Reciprocal six-bank comparison before correction](comparable.tsv) | 15 | 0 | 6 | 2 |
| [Updated · B calibration repeat](repeat.tsv) | **16** | 0 | 5 | 2 |
| [Sensitivity · eligible dispersion on F5](sensitivity.tsv) | 16 | 0 | 5 | 2 |

These are numerical comparisons of selected development policies. They do not count distinct competitors or confirm superiority on future data. Four of the 16 updated numerical leads have an archived lower interval bound above zero. The intervals have different grouping units, are conditional on their respective protocols and omit multiplicity correction. Repeated drug and protein groups make them dependent.

## What moved

- [C2](../c2/RESULTS.md) gains two initial hits over the historical tie at 51 on 100 previously inspected drugs. The declared policy leads the PPB3 refit by two percentage points, with a scaffold interval from −2.83 to +6.73 points. A separate selection using historical training performance would have used the 49-hit fallback.
- [H1](../h1/README.md) improves three Kd rows. A single policy returns 30 of 180 measured weak records compared with 38 and 35 for PPB3 mean and maximum, respectively. Preference reaches .810550 versus .525999 for ConPLex over 29 panels. Two papers matter disproportionately.
- [H6](../h6/README.md) gains one numerical lead on opposite preferences under the original equal-screen and pair convention. A pooled calculation favours PPB3. Choosing an active receptor still trails PPB3 and PPB4.
- [F5 calibration repeat](../f5_receptor/support/README.md) raises precision from .942257 to .948969 versus historical Komet at .945365. At separate validation MCC cutoffs the paired difference is +.00360 [−.01708, +.02487]. Recall increases by .08068 [+.04533, +.12543]. The repeat follows earlier inspection of the same assessment. The A allocation loses on precision. The models used different training sets. The B result therefore earns a numerical lead with uncertain transfer. The earlier [eligibility sensitivity](../f5/RESULTS.md) reaches .956197 precision with different validation and assessment bank counts. At equal calls, a different AIGIS policy recovers 54 more reports. These alternatives earn no additional rows.
- PKIS1 remains difficult. The [within-molecule preference ensemble](../kinase/preferences/README.md) reaches .408723 versus .413560 and .599805. PPB3 retains the AUROC advantage. The two METZ rows have no new score.

## Reading the data

`advantage` and `vs_phase20` are absolute differences with the sign chosen so that a positive number favours AIGIS or the newer version. Smaller Weak@10 values are better. Relative percent divides the signed difference by the magnitude of the competitor's estimate. Values are proportions unless the metric itself counts records. The historical fields in a closed row reflect previously published comparisons only.

The file-specific interpretation, including unmatched training conditions, is in `scope`. The [generation script](../../manuscript/register22.py) reads the signed public tables, reconstructs every comparison and checks the original competitor and sensitivity values. Use `python research/phase22/manuscript/register22.py` from the repository root to check it, or append `--write --out OUTPUT` to create a separate copy. All four files in the generated record use canonical UTF-8 and LF line endings. No private inputs or model calls are required.
