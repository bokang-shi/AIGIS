# From interaction discrimination to screening yield

This archive covers four previously reviewed ConPLex public pair benchmarks. The fixed-compute question here is how many **recorded positive pairs** each method returns for a given follow-up budget. Missing BioSNAP reports do not establish inactivity. These experiments do not assess clinical utility.

## Equal numbers of follow-ups

| BioSNAP split | Pairs | Follow-ups | Komet positives | Adaptive plus relation positives | Difference | Paired 95% range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unseen drugs | 5,593 | 2,296 | 2,115 | 2,203 | +88 | +37.7 to +161.4 |
| Unseen proteins | 5,340 | 1,629 | 1,540 | 1,590 | +50 | +7.2 to +128.4 |

The five-seed repeat uses Komet's **count** at its archived operating point and ranks each method's own predictions to that count. The ranges come from 2,048 paired resamples of both axes with re-ranking at the same workload. They condition on these fitted, development-selected models. At their own validation-selected cutoffs the methods submit different numbers of pairs. On unseen proteins the combined score has precision 0.89848 and recall 0.80334. Komet has 0.94537 and 0.59736 respectively. The fixed-workload gain and the precision shortfall can both hold.

| Historical split | Pairs | Prior adaptive AUROC | Adaptive plus relation AUROC | Fit set |
| --- | ---: | ---: | ---: | --- |
| BindingDB | 13,289 | 0.950345 | 0.947868 | Three seeds |
| BioSNAP, original | 5,497 | 0.978122 | 0.978863 | Three seeds |
| BioSNAP, unseen drugs | 5,593 | 0.941684 | 0.949094 | Five new seeds |
| BioSNAP, unseen proteins | 5,340 | 0.936671 | 0.939168 | Five new seeds |

The neural learner connects historical examples to one another before scoring the new pair. The combined score equally mixes that model and the archived adaptive pair model in log-odds space. The comparison holds the split and submitted rows fixed. The models have different inputs and compute budgets. Repeating the fit on the same public outcomes tests training variability only. No change to the historical comparison tally follows from selecting these exploratory configurations. The crossed double-exclusion studies use a separate population and protocol in [crossed](../crossed).

## Check the public evidence

From the repository root, run `python -B research/phase20/competition/test_evidence.py`. This standard-library check reconstructs the precision, recall, effect and workload arithmetic and checks the 154-entry private weight index.

* [Comparison](evidence/comparison.tsv) gives absolute AUROC, AP, MCC, confusion counts and thresholds identified by their validation rule. [Effects](evidence/effects.tsv) reports paired differences at the archived rule. Each row specifies the reference.
* [Budget](evidence/budget.tsv) gives absolute yield. [Yield](evidence/yield.tsv) records changes in recovered positives under compound, protein and crossed resampling. [Sensitivity](evidence/sensitivity.tsv) varies the validation threshold selection.
* [Panels](evidence/panels.json) and [models](evidence/models.json) give receipt, forecast and model hashes. Files with individual predictions and model parameters are private.
* [Graph protocol](HISTORY_SETS.md), [operating points](OPERATING.md) and [workloads](BUDGETS.md) define the controls and interpretation.

## Private reproduction

Use the archived, authorised data root. It must contain `phase13_2026-12-18/competition/outputs/cp` with the feature matrices, prediction bundles and frozen head scores, the four corresponding public CSVs in `phase13_2026-12-18/competition/external/cpdata/dataset` and the pinned `phase19_2026-12-26/results/competition/binary/{validation.json,results.tsv}`. Use a separate output root. Keep LF endings for byte verification. The fitting commands require a BF16-capable GPU, PyTorch, NumPy, SciPy, pandas, scikit-learn and threadpoolctl. On a cluster run them inside scheduled allocations. Each command starts a separate interpreter.

```sh
cd research/phase20/competition
: "${AIGIS_DATA:?Set the private input root}" "${XX_OUT:?Set a fresh output root}"
export AIGIS_DATA XX_OUT
export CP_DATA="$AIGIS_DATA/phase13_2026-12-18/competition/outputs/cp"
export PYTHONPATH="$PWD:$PWD/../crossed"
python -B -c 'import history_read20 as a; a.validate()'
python -B history_sets20.py binding bio drug protein
python -B history_read20.py binding bio drug protein
python -B operating20.py drug protein
python -B history_repeat20.py drug protein
python -B equal_work20.py drug protein
python -B aggregate.py "$XX_OUT/competition" "$XX_OUT/tables"
```

The first and repeat studies use distinct directories. To regenerate tables from the signed outputs alone, run just the last command with a new destination. The scripts keep source hashes, model states and row-level forecasts outside the repository. Hardware and library differences may affect retraining. The aggregate tables describe the archived jobs.

For the 23 historical deficits and the preserved December 23 register, see the [cross-benchmark record](RECORD.md).
