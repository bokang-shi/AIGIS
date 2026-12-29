# Do protein relationships help the molecular kernel?

**The clearest improvement was in recovering reported active targets.** In 18,323 later development molecules, the model with true protein relationships gained .004373 MAP@10 over the matched reassignment. It returned 202 more observed actives and 114 more observed weak targets at ten. The same comparison also using assay-panel relationships was less certain. Neither protein contrast gave clear evidence of better ordering of active versus weak reports on the same molecule.

This [prespecified comparison](KERNEL_ABLATION.md) followed inspection of the parent [chemistry experiment](KERNEL_RESULTS.md). It is a grouped development result on mixed historical sources including B and W. One identity alert stayed excluded. The earlier clock, reserved data and legacy candidate calibration were absent from the fit and predictions. The extra analysis restricting the model to shared candidates was designed after the initial comparison.

## What the seven models saw

Each condition had the same historical ligand evidence, eight local molecular scores and five-view Tanimoto regression. The tested difference was which target relationships were available to the six further inputs. The protein matrix used .32 sequence similarity, .34 protein language-model similarity, .13 family, .13 molecular function and .08 pathway. The panel matrix carried historical co-observation. Mixed matrices used .55 protein and .45 panel. Reassignment changed the protein identity mapping while matching historical support.

| Condition | Inputs alongside ligand evidence |
|---|---|
| direct | Receptor-local chemistry only |
| annotated | Local chemistry and the protein matrix |
| permuted | Same arrangement with reassigned proteins |
| assay | Local chemistry and the panel matrix |
| aligned | Local, protein, panel and their mixture |
| shuffled | Local, reassigned protein, panel and the corresponding mixture |
| retained | The original full model with both aligned and reassigned channels |

The [input map](chemical_axes20.py) duplicates selected channels to keep feature width and feature subsampling fixed. The number of distinct signals changes. The retained 96-candidate shortlist uses aligned channels. Only the later scoring features see the two auxiliary reassigned channels. Retained and aligned had identical ordered candidate IDs for all 2,052,176 positions at 112.

We refitted all seven downstream learners with each of four omission roles. A training molecule from role g for a learner excluding k received outputs from base learners excluding both k and g. The six original omitted-pair chemistry fits do not use receptor graphs. Each condition rebuilt its proposals, additional 16 nominees, historical score frequencies and placement model using the available inputs. At issue, each molecule used raw re-encoded forecasts and the appropriate omitted-role learner. The retained fit reproduced the prior candidate identities, margins and displayed choices exactly at both widths. Replacing an unused input by undefined values and reversing the input columns were separate synthetic checks.

## Results

MAP@10 uses the 14,631 molecules with a reported active. Active and weak counts use every eligible molecule, including those without active reports. Preference is the molecule-average fraction of reported active–weak pairs with the active ranked higher, with half credit for pairs where both were omitted. There were 6,119 molecules with both reports. A missing measurement is unknown. Each list returns ten targets from the 2,117-protein axis. The two widths restrict candidate choice, with the same fitted learner.

| Model | MAP from 96 | MAP from 112 | Active / weak first | Active / weak in ten | Preference |
|---|---:|---:|---:|---:|---:|
| direct | .654661 | .662520 | 9,028 / 1,392 | 13,794 / 6,406 | .761257 |
| annotated | .661849 | .668001 | 9,081 / 1,388 | 14,008 / 6,706 | .756818 |
| permuted | .655738 | .663628 | 9,049 / 1,390 | 13,806 / 6,592 | .758518 |
| assay | .660965 | .666975 | 9,099 / 1,382 | 13,896 / 6,676 | .767331 |
| aligned | .664824 | .671065 | 9,127 / 1,370 | 14,113 / 6,708 | .772251 |
| shuffled | .660800 | .668069 | 9,110 / 1,382 | 13,919 / 6,618 | .771675 |
| retained | .665887 | .671951 | 9,108 / 1,370 | 14,199 / 6,687 | .778853 |

The last three columns use the 112-candidate lists. [Complete results](evidence/axis_metrics.tsv) include counts for unmeasured targets, which account for most of each list.

| Contrast at 112 | Δ MAP@10 | Paired 95% interval | Δ active / weak first | Δ active / weak in ten |
|---|---:|---:|---:|---:|
| Annotated − permuted | +.004373 | [.000963, .007783] | +32 / −2 | +202 / +114 |
| Aligned − shuffled | +.002997 | [−.000147, .006140] | +17 / −12 | +194 / +90 |
| Annotated − direct | +.005480 | [.001691, .009270] | +53 / −4 | +214 / +300 |
| Assay − direct | +.004454 | [.000885, .008023] | +71 / −10 | +102 / +270 |
| Aligned − assay | +.004091 | [.000959, .007223] | +28 / −12 | +217 / +32 |
| Retained − direct | +.009431 | [.003188, .015673] | +80 / −22 | +405 / +281 |
| Retained − aligned | +.000886 | [−.001833, .003605] | −19 / 0 | +86 / −21 |

The first two rows are the primary protein comparisons. Intervals use paired molecule differences clustered by the connected study and identity groups. The MAP estimates cover 1,050 groups with positives. Nominal intervals have no multiplicity correction. [Fold results](evidence/axis_folds.tsv) show annotated minus permuted was slightly negative in one of four roles (−.000490). Its minimum after dropping any one group was +.003512. Aligned minus shuffled improved in all four roles but the interval crosses zero. [Within subsets](evidence/axis_subsets.tsv), annotated minus permuted gained .001712 in 12,353 single-active molecules and .018802 in 2,278 multiple-active molecules.

For annotated versus permuted, 15 weak leaders became active and 12 active became weak. Exchanges with unmeasured leaders contributed the remaining 29 net active firsts. Aligned versus shuffled had 19 and 18 corresponding active–weak reversals, plus 16 net active firsts from unmeasured exchanges. Preference changes were −.001699 [−.011484, .008086] and +.000576 [−.013425, .014577]. Retained versus direct improved preference by .017596 [.002056, .033137], a broader contrast that also includes assay evidence and the auxiliary controls. The [paired effects](evidence/axis_paired.tsv) separate these interpretations.

## Ranking among shared identities

The [movement counts](evidence/axis_movement.tsv) show 363 actives entered and 161 left ten with annotated versus permuted. Only 24 entrants and one departure were unavailable to the other 112-candidate model. We then removed every candidate that did not occur in both arms and ranked the intersection using each arm's already issued margins. Every molecule retained at least ten shared choices. No new training or substitution was used.

| Contrast | Median shared candidates | Δ MAP on intersection | Paired 95% interval | Full Δ less shared Δ | Net active first / ten on intersection |
|---|---:|---:|---:|---:|---:|
| Annotated − permuted | 104 | +.004336 | [.000947, .007725] | +.000036 | +32 / +195 |
| Aligned − shuffled | 105 | +.003066 | [−.000077, .006209] | −.000069 | +17 / +198 |
| Aligned − assay | 106 | +.004057 | [.000929, .007186] | +.000034 | +28 / +212 |
| Retained − direct | 102 | +.009244 | [.003093, .015396] | +.000186 | +80 / +375 |
| Retained − aligned | 112 | +.000886 | [−.001833, .003605] | 0 | −19 / +86 |

Most of the gain survives when new targets are unavailable at the final selection step. Upstream candidate selection and the competition among original candidates can still influence the margins. The difference between full and restricted results is a post-scoring sensitivity, with no claim of causal separation. Breaking ties by target number gave identical aggregate results at 112. See [support](evidence/axis_common_scope.tsv), [paired decomposition](evidence/axis_common_decomposition.tsv) and [returns](evidence/axis_common_summary_rows.tsv).

## What the no-graph control excludes

The isolated [local worker](local_only20.py) re-encoded all later SMILES. The direct posterior uses only receptor-local molecular statistics. Training sample weights use local fingerprint ranks from `admission/sweep20.py` and group sizes from `admission/arc20.py`. The direct design in `admission/dual_train20.py` uses the local evidence without graph columns. The historical reference still contains receptor identities, reports, signed measurements, ligand chemistry and role information.

The [access audit](local_audit20.py) restricted numerical input archives to measured and broad fingerprints and the historical library. The library reader permitted only address, pointer, target, role, primary identity and eligible-axis fields. It allowed only direct posterior weights from the fold folders. Software and integrity manifests for the shared backend were still required. Each role wrote a fingerprint of its outputs before access to the comparison values. All 349,108,119 entries for nine local scores across 18,323 × 2,117 matched, as did the five fingerprints and raw and neutral identities. Removing the other channels physically on sixteen separate held probes gave exactly the same direct-model margins and both widths of orders. See the [whole re-encoding proof](evidence/axis_query.json) and [issued records](evidence/axis_issued.json).

Reproduce the aggregate audit without private requests using `python verify_common20.py`. The checks include the 28 weight registrations, candidate and score commitments, roster denominators, all role sums, 162 paired effects, ten common-support tests and 300 derived estimates. The accompanying [model register](evidence/axis_models.json) contains checksums, with no model data.

| Stage | Release | CPU job |
|---|---|---:|
| Grouped refits | a820b9d1809b9fdc | 346240 |
| Raw local pilot | 63f6a7645ab3c1e9 | 346307 |
| Full local re-encoding | 6a69050e4b6bf9b2 | 346312 |
| Sealed model outputs | 6831dbd67c576069 | 346348 |
| Outcome read | 855d76f98f0367a8 | 346394 |
| Shared-candidate diagnostic | ae372b33df278974 | 346430 |

The previous common-support attempt stopped before scoring because the frozen scorer had not yet installed its interval helper. Job 346430 verified that helper against the scorer and completed the same comparisons.

The [target-level follow-up](KERNEL_DISTANCE.md) examines how the added returns depend on ligand novelty and amount of prior activity.
