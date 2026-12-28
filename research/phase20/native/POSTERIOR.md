# Independent prediction over the original 2,117 human proteins

**The strongest prespecified molecular comparison reaches .652460 MAP@10 on 21,841 eligible raw structures.** A direct chemistry model reaches .642543. Protein reassignment matched to historical coverage gives .641742. Most of the biological difference comes from the later cohort. This is a grouped, inspected development comparison. The learned policy is fitted without the global candidate calibration used in the historical native chain. No reserved evaluation, prospective date claim, or claim about the full reviewed proteome follows.

## Measured results

Each query receives a list of ten chosen directly from 2,117 identities. The model uses no other incoming compounds. A weak prediction in these tables means a returned target with an observed weak measurement. All counts include queries with no reported active. Hit@1 and mean AP use only queries with an active report. Each AP denominator includes every reported active for that query, including those outside the eligible axis. An earlier query whose only active lies outside that axis contributes zero. Exclude 14 earlier identity alerts and one later alert before prediction. No archived order fills those rows.

| History and method | MAP@10 | Hit@1 | Active / weak at one | Active / weak at ten |
| --- | ---: | ---: | ---: | ---: |
| Earlier assigned carrier | .686490 | .652928 | 2,297 / 34 | 3,852 / 315 |
| Earlier chemistry | .703480 | .674247 | 2,372 / 31 | 3,886 / 341 |
| Earlier reassigned proteins | .702967 | .673110 | 2,368 / 33 | 3,901 / 338 |
| Earlier aligned proteins | .704325 | .673962 | 2,371 / 29 | 3,896 / 344 |
| Later assigned carrier | .608178 | .563324 | 8,242 / 1,284 | 13,077 / 5,854 |
| Later chemistry | .627891 | .581778 | 8,512 / 1,346 | 13,291 / 6,258 |
| Later reassigned proteins | .627021 | .577883 | 8,455 / 1,364 | 13,318 / 6,258 |
| Later aligned proteins | .639989 | .588271 | 8,607 / 1,340 | 13,723 / 6,714 |
| Pooled assigned carriers | .623358 | .580693 | 10,539 / 1,318 | 16,929 / 6,169 |
| Pooled aligned proteins | .652460 | .604882 | 10,978 / 1,369 | 17,619 / 7,058 |

Earlier has 3,518 eligible queries, all with an active report. Later has 18,323 eligible and 14,631 with at least one active. Pooling sums the AP numerators and divides by 18,149. Relative to the carrier, 439 more active first choices accompany 51 more weak first choices. The ten lists recover 690 more active and 889 more weak measurements. The improvement includes greater measured coverage, so ranking alone does not establish a better pharmacological classifier.

| Aligned protein minus control | Earlier ΔMAP (95% CI) | Later ΔMAP (95% CI) | Both ΔMAP (95% CI) |
| --- | ---: | ---: | ---: |
| Chemistry | +.000845 [−.002170, +.003859] | +.012098 [+.002112, +.022084] | +.009917 [+.001750, +.018083] |
| Reassigned protein information | +.001357 [−.001358, +.004073] | +.012968 [+.002528, +.023408] | +.010718 [+.002197, +.019238] |
| Assigned carrier | +.017835 [+.011291, +.024378] | +.031811 [+.021291, +.042331] | +.029102 [+.020465, +.037738] |

These are paired study-cluster intervals. Development inspection and multiple comparisons remain relevant. Against chemistry the later difference is positive in three roles. Omitting any single later study leaves at least +.008280. The earlier aligned result exceeds chemistry in three roles but overlaps the reassignment interval. The earlier panel kernel alone reaches .705285, and the earlier conditional sign ordering alone falls to .497624. The stronger first-level chemical model is the more convincing finding on that history.

## How the calculation works

* Screen molecules by raw, neutral and primary-fingerprint identity. Use the fixed historical profiles only. The earlier bank has 794,027 distinct profiles and the later bank 953,394. The mixed B/C/P/W history is retrospective. It does not establish publication chronology, and the contemporary protein features are also retrospective.
* Recompute five packed fingerprint views from each approved expression. For each target condition on up to 12 chemically close historical ligands. Compare the original ligand covariance, a reversed residual covariance, independent residuals, and reassigned activity roles. Use an opportunity comparison to separate report probability from measured sign.
* For biological transfer find 24 supported other targets and leave the recipient out of its own correction. Align its kernel using sequence, protein language features, families, function and pathways. Compare coverage-matched reassignment, historical co-measurement alone and a combined kernel. The earlier build recomputes support, reassignment and exposure kernels from its own donor bank. It moved 2,114 of 2,117 receptor assignments in the matched control. Across 108 dense ligand checks the maximum absolute error was below 1.4 × 10⁻⁸. The independent protein solves and own-feature interventions passed a 2 × 10⁻⁹ tolerance.
* Predict held groups using four omitted-role models on each separate bank. The earlier operation trains 48 treesets, 12 alternatives in each of four roles with a fixed sampling rule and training budget. The later study consumes the already issued molecular logits, before any Joint operation. Neither new route consumes XV/XVI nominations or scores, library votes, models trained on the entire development cohort or earlier rankings. It uses the same development documents multiple times for selecting methods. The estimates are out-of-group and exploratory.

The earlier historical scanner originally tried to compile the new ligand kernel from the older source root (345570). The corrected binding verifies three shared files byte for byte and chooses the separate solver source before import. It passed before a learner ran. The four earlier blocks reproduced all 104 signed columns of the earlier carrier run, including the independent orders, eight logits, eligibility and fingerprints. For later, 183,230 molecular choices reproduced the earlier molecule-only baseline.

## Running the private models

The [earlier prescription](EARLY_GP_PLAN.md) and [later prescription](POSTERIOR_PLAN.md) specify different histories. Each client needs an isolated Python worker, registered coordinates, signed packages checked by the modules, LightGBM, NumPy, SciPy, RDKit, the molecular implementation and compilation support for signed CPU kernels. Never pass a blanket clearance. A caller must independently screen the history-specific raw and neutral identities. The scanner verifies the primary fingerprint and cannot waive a veto.

```python
# Earlier clock
from early_posterior20 import Earlier
early = Earlier(earlier_history_directory, earlier_model_directory, model_digest, threads=8)
response = early.submit(approved_smiles, identity_clear)
top10 = response.orders["protein"]
```

```python
# Later clock, in its own initialized worker
from posterior_one20 import Independent
late = Independent(threads=8)
response = late.predict(smiles, identity_clear)
positions, top10 = response.positions, response.orders["protein"]
```

The earlier call rejects a list containing an uncleared input. The later call returns accepted positions into the original request. An entirely rejected request has no orders. Both use a mean over fitted roles by default on new compounds. Historical comparisons use the specific held role. Mean-role checks establish stability, without assigning held-role performance to the mean model. The public records contain no molecule identities or weights.

## Evidence

The first later-only read held the earlier assigned carrier unchanged and reached .649003 pooled. The following build changes the earlier model too. In the [earlier comparison](evidence/earlier_gp_metrics.tsv) the ordinary pooled rows hold the later `protein` prediction fixed. Names starting with `both_` use the corresponding comparison on both clocks. The pooled `protein` row uses aligned protein on each clock. Keep [.649003 controls](evidence/solo_metrics.tsv) and [original carriers](RAW_CLEAN.md) as separate comparisons.

| Stage | Job and release | Files |
| --- | --- | --- |
| Later molecule issue after the four string passes | 345477, 2de787c116a08603 | [Issue](posterior_issue20.py), [receipt](evidence/solo_direct.json) |
| Later raw API and paired readout | 345485, d467361d75eea2f2 and 345495, cac96bbbeba09e48 | [Checks](evidence/solo_raw.json), [summary](evidence/solo_summary.json), [intervals](evidence/solo_paired.tsv), [roles](evidence/solo_folds.tsv) |
| Earlier kernel and role training | 345611, 06f7d774864c8ac2 and 345638, 4cd3286cb5e85784 | [Kernels](evidence/earlier_gp_cells.json), [training](evidence/earlier_gp_train.json) |
| Earlier direct raw calls | 345650, 59ef4ffae8032a35 | [Issue](evidence/earlier_gp_issued.json), [checks](evidence/earlier_gp_checks.json) |
| Two-clock readout | 345684, 49416b2769f896ff | [Summary](evidence/earlier_gp_summary.json), [intervals](evidence/earlier_gp_paired.tsv), [roles](evidence/earlier_gp_folds.tsv) |

Run `python verify_earlier_gp20.py` for a standard-library verification including the previous two stages. It checks all tabular digests, paired AP directions, cohort totals, group and role counts, first and ten denominators, off-axis handling through preceding checks and inherited comparison totals. The final summary SHA-256 is `b32de55e807b00669c1bffd6f344e847ff738b653cb72e8d757f0bb5d21e2a5f`.

