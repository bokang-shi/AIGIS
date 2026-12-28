# Predicting a new compound and a new protein together

An association model can improve at pooling records while getting worse at choosing a protein for one molecule. The crossed studies preserve both questions. Every test cell removes **both** its drug partition and its protein partition from the fitting set. The two source panels are BindingDB development (14,928 measured records) and BioSNAP development (9,766 records, including sampled non-reports). The independent challenge remains sealed.

## Results on the source panels

The figures below use the same 96 cells per source. The four-by-four allocations are repeated six times on overlapping records. Average the 16 cells within each allocation, then the six allocations. Within-drug discrimination gives equal weight to every molecule with both signs in that cell and asks how often it prefers the correct protein. Within-protein discrimination reverses the two axes. AP is average precision on pairs. It is distinct from catalogue MAP@10. Neither a protein preference nor a pair probability is a library-aware Joint Prediction result. The local code name `joint` denotes joint training objectives.

| Data | Report and method | AUROC | AP | Within drug | Within protein |
| --- | --- | ---: | ---: | ---: | ---: |
| BindingDB | XVIII · initial | .665192 | .542907 | .626668 | .555164 |
| BindingDB | XIX · reference | .689345 | .573670 | .632365 | .555164 |
| BindingDB | XIX · midpoint | .693958 | .577738 | .615773 | .560424 |
| BindingDB | compromise_a · shared | .695404 | .580653 | .624982 | .565466 |
| BindingDB | compromise_a · aligned_independent | .697245 | .581563 | .620828 | .565466 |
| BindingDB | compromise_a · aligned_both_conditional | .690852 | .576221 | .638882 | .565466 |
| BindingDB | regime_a · marginal_gain | .699625 | .582528 | .615184 | .567687 |
| BindingDB | regime_location_a · real_drug | .698861 | .582908 | .620828 | .564869 |
| BindingDB | integration_a · bank_integrated | .700524 | .584101 | .621974 | .568876 |
| BindingDB | integration_a · wide | .701623 | .584752 | .621055 | .570676 |
| BindingDB | integration_a · conditional_mixture | .693293 | .577872 | .641046 | .568876 |
| BindingDB | shape_a · add_shape | .685723 | .572501 | .622809 | .568285 |
| BindingDB | profile_a · ordered_protein | .703004 | .585969 | .633140 | .570676 |
| BindingDB | profile_a · uncovered_protein | .708659 | .587780 | .644306 | .570676 |
| BindingDB | repeat_profiles_a · replicated | .708164 | .587781 | .644248 | .570676 |
| BindingDB | repeat_profiles_a · no_t5 | .710392 | .585931 | .659506 | .570676 |
| BindingDB | repeat_profiles_a · concordant | .710044 | .587336 | .652746 | .570676 |
| BioSNAP | XVIII · initial | .825306 | .842796 | .794173 | .735741 |
| BioSNAP | XIX · midpoint | .840591 | .853307 | .814964 | .746568 |
| BioSNAP | examples_a · joint_plus | .845604 | .857325 | .820035 | .753131 |
| BioSNAP | examples_a · aligned_increment | .846050 | .857508 | .819967 | .752973 |

The [estimates](evidence/estimates.tsv) identify the first named analysis for each study and the exploratory alternatives. The two attractive BindingDB alternatives exploit different contributions. The high pooled variant improves AUROC by .003287 relative to the midpoint (approximate 95% interval −.002307 to +.008881). The conditional variant improves within-drug discrimination by .006518 over the previous balanced score (−.009412 to +.022448). A reassigned control still reaches .697106 AUROC. The high pooled score cannot establish that the aligned information caused this change.

The stronger BioSNAP exploratory result differs from the midpoint by +.005459 AUROC (+.002788 to +.008129) in the same direction in all six allocations. More directly, `joint_plus` versus `shuffled_plus` improves AUROC by .001844 (+.000725 to +.002963) and within-drug discrimination by .004527 (+.000818 to +.008235). This is an incremental comparison on a fixed base, with other sources of biological information retained. It does not isolate the effect of removing all biology. The model predicting signed individual evidence hurt the corresponding BindingDB comparison.

### Separating measurement history from preference

In BindingDB the 11,232 multinomial fits in the integrated study model measurement patterns and observed sign jointly. Each training intersection uses its own sampling categories. A new pair needs no test-panel size, drug prevalence or information on the other test records. The primary historical-panel comparison improves over the XIX midpoint by **.006567 AUROC** (approximate 95% interval .001740 to .011393) and improves on the earlier aligned forecast by .003280 (.000639 to .005920). Both wide and conditional adjustments are exploratory. The latter lifts within-drug performance over the midpoint by .025273 (.00558 to .04497) while giving up much of the pooled gain. The two objectives warrant different reporting.

The [paired controls](CONTROLS.md) are a post hoc reanalysis of the same fits. Keeping all six landmark draws, the aligned product improves **drug ordering within a protein** by .008267 over reassignment (.002526 to .014008), by .008233 over a chemical correction (.002060 to .014406) and by .007293 over an additive correction (.002674 to .011912). It improves pooled AUROC by .002673 over the additive version (.000622 to .004723). Its pooled contrast against reassignment includes zero. Its **protein ordering within a drug** is lower than reassignment by .006416 (−.013259 to .000426). Only the first three draws have corresponding within-sign label shuffles. With that exact budget, intact measurement strata add .003812 pooled AUROC (.000027 to .007596). Do not compare the three shuffled fits directly against the six-draw blend to attribute an effect. All the corrections retain the previous protein-aware forecast.

[Paired effects](evidence/paired.tsv) use the analytical, two-axis clustered procedure in [score20.py](score20.py), retaining paired dependence across the six allocations. These intervals are conditional on the fitted systems and the development sample. They do not incorporate all model selection, refits or source shifts. A sampled BioSNAP non-report is not a measured weak interaction. The independent 1,779-pair BindingDB evaluation stays closed.

## What the receptor correction changes

The [paired geometry study](GEOMETRY.md) tested adding a full interaction score from Uni-Mol molecular views, SaProt protein views and ProtT5. Its primary arm hurt discrimination on BindingDB development. The [follow-up](DEPENDENCE.md) asked a different question. For each held receptor, average the trained model's score over all distinct drugs in that training intersection. Compare that average between two versions of the receptor encoding. This gives a receptor-specific shift. Within one evaluation cell it can change the ranking of proteins for a drug. It cannot change drug ordering at the same receptor.

The most interesting result is a contrast of the masked and scrambled annotations. The general model is unchanged. The shift uses half the difference between the two training-bank averages, added to the existing `wide` prediction. The analysis named `uncovered_protein` was exploratory. The [repeat](STABILITY.md) specified this contrast up front and drew four new sets of historical landmarks. It gained .014206 AUROC [95% interval .007205, .021208] and .028475 within-drug AUROC [.007063, .049888] against the Phase XIX midpoint. The more informative comparison against `wide` was +.006541 [.000721, .012360] and +.023194 [.011276, .035111]. Removing an additional fifth of the training clusters on each axis **from the correction only** retained .705097 AUROC.

The exploratory `no_t5` variant leaves ProtT5 out of the added contrast only. Its within-drug advantage over `wide` is +.038452 [.018969, .057935]. Its overall AUROC advantage over `wide` is less certain at +.008769 [−.002948, .020486]. Replacing masked structural symbols with intact ones did not improve that result. The scrambled symbols could themselves distort the representations. This study supports an adjustment to the receptor score. It does not establish a causal advantage of structural information. The repeat reuses outcomes. All intervals condition on the development choices. None use the separate challenge.

## Reproducing the research

This directory contains the scoring and training code used in the analyses plus historical prerequisites from the previous phase. Some earlier libraries also define their own experimental entry points. The following list specifies the ones used here. Keep LF line endings and assertions enabled. Use Python 3.11, NumPy, SciPy, threadpoolctl, LightGBM 4.6, PyTorch with CPU support and a C++ compiler with OpenMP. Run computational work only on allocated workers, with one BLAS thread for each subprocess and `THREADS` no larger than the allocation.

1. Use a private copy of this directory. Set `CZ` to the cold-start input root, `XVIII` and `XIX` to the authenticated archive roots, `XX` to the current persistent research root, `SCR` to the regenerable working root and `TMPDIR` to an isolated build directory. Set the worker identifier in `PBS_JOBID`. Never put query histories, compounds, row mappings or models into the checkout.
2. The [input index](evidence/inputs.json) uses those variable names as prefixes. Restore exactly the three signed sidecars listed there from the private preparation release into the private code copy. The mapping allows a single unambiguous sequence match per receptor. For the actual analyses, use `prepare20.py` to verify the published feature definitions and privately materialise both array banks. The prior authorised report in `XIX/workstation/results/crossed/nearby01/report/<dataset>` supplies the historical reference forecasts. Each file must match the parent receipt. `reference19.py` supplies the pack reader. Its separate historical reconstruction routine is outside this replay.
3. Run `python series20.py bindingdb biosnap` for the [chemical series comparison](SERIES.md). Run `coexposure20.py` and `trails20.py` with the same two arguments for [auxiliary reporting](COEXPOSURE.md) and [three-link paths](TRAILS.md). `repeat20.py` uses the coexposure report for the [repeated path study](REPEATED.md).
4. `python compose20.py` recombines the signed series and repeated-path results. `examples20.py` takes a single dataset argument to fit the [individual-example model](CONTEXT.md) on the recombination. `preferences20.py` uses the corresponding signed individual-example report to train a [contrast model](PREFERENCES.md) on each dataset. Use the corrected, wide integer class counts included in this source. The archive excludes the preliminary failed runs.
5. Run `python location20.py bindingdb biosnap` for the [counterparty calculation](LOCATION.md) and `python regime20.py bindingdb biosnap` for the [historical measurement analysis](REGIME.md). Both read `compromise_a`. Run `python regime_margins20.py` for its [marginal analysis](MARGINS.md), then `python integrate20.py` for [historical landmark integration](INTEGRATE.md) and `python contrast_panels20.py` for the [paired controls](CONTROLS.md). These last three operations cover BindingDB development only.
6. For the BindingDB geometry extension, work in a **private copy** of this directory with the existing Phase XIX frozen Uni-Mol, SaProt and ProtT5 assets. The [recovery index](geometry_inputs.json) lists the source versions of the five upstream encoders and pooling scripts that the study verifies by SHA-256. Copy those five files from the listed private release's `crossed` directory into the private working copy. They are hash inputs only in this workflow. No downloads or refits of the encoders are required. Run `python gallery20.py` to verify the blocks and reconstruct the temporary arrays in `SCR/crossed/unpaired_geometry_a`. The signed inventory stays under `XX/crossed/unpaired_geometry_a`. Run `python shape20.py`, `python dependence20.py` and `python stability20.py repeat` in sequence, observing the replay boundary below. The parameter files for the repeat are in `XX/models/crossed/repeat_profiles_a`. Keep the geometry and protocol files byte-identical, including LF line endings. The annotation-control branch uses the separate archive documented below.
7. Inspect `XX/crossed/<study>/report/<dataset>/verified.json` against [the private report index](evidence/receipts.json). Its per-job model records identify the training partitions, prediction digests and model receipts. Fitted parameters and forecasts are stored below `XX/crossed/<study>/fits` and `XX/models/crossed/<study>` as appropriate to the method. The composition step reuses previous records without another fit. The number of manifest records is not the model count.
8. Run `python record.py "$XX/crossed" new_directory` in the restored private copy with the annotation dependencies to extract the four aggregate summary files. This reader needs the signed report and four aggregate tables per panel. It imports no datasets or models. The separate input index records the version of each private prerequisite. Run `python -B -m unittest -v test_research` from this directory in a numerical environment to check synthetic partitions, ties, the candidate set and signed readouts.

**Replay boundary.** Downstream code pins parent reports by byte digest. The signed snapshots include run metadata, and new hardware and refits can change model digests. To replay descendants exactly, restore the listed parent assets and original reports. Use a separate output root for refits, compare memberships, forecasts and performance, and record a new lineage with its own explicit hashes when changing parents. Keep the original receipts. Never suppress a verification assertion to make a new run resemble the signed one.

## Which axis improves in the latest double exclusion?

The [annotation controls](ANNOTATIONS.md) repeated protein projection with two new within-chain shuffles, residue-conditioned controls and a rotation. The main masked-versus-shuffled contrast on BindingDB reached 0.706172 pooled AUROC. Against the earlier wide estimate it improved within-drug AUROC by 0.00805 (paired interval 0.00019 to 0.01591). The pooled change of 0.00455 had an interval from −0.00174 to 0.01084. Additional controls were less favourable than the original exploration. These shifts change the ranking of proteins for one compound. They cannot change the ranking of compounds for one protein. A reproducible contribution from aligned structural symbols remains unresolved.

The [conditional experiment](CONDITIONING.md) addresses the other axis. It learns from the observed positive set in each historical receptor panel, holding the number of active compounds fixed. Each score below is the mean over the same 96 crossed development cells. All models use the same 14,928 observations and six overlapping allocations.

| BindingDB score | Pooled AUROC | AP | Within drug | Within protein |
|---|---:|---:|---:|---:|
| Historical midpoint | 0.693958 | 0.577738 | 0.615773 | 0.560424 |
| Protein adjustment, `no_t5` | 0.710392 | 0.585931 | 0.659506 | 0.570676 |
| Prespecified chemical increment, `in_total` | 0.709667 | 0.585847 | 0.659506 | 0.571326 |
| Binary chemical increment, `in_classifier` | **0.712380** | 0.584716 | 0.659506 | 0.564520 |
| Conditional minus pooled, `condition` | 0.708534 | 0.585299 | 0.659506 | **0.575738** |

The last two configurations are exploratory. The pooled leader ranks compounds for a fixed protein less well than its parent. The final row improves on the historical midpoint on all four measures in each allocation. The within-protein change over its immediate parent is 0.00506 (−0.00505 to 0.01517). These results support retaining a choice of research configurations for comparison. They do not establish the conditional likelihood as a superior training objective.

### Reproducing the follow-up

1. Use the previous geometry replay through `stability20.py repeat`. In that private copy, restore the five dependency files listed in [annotation_inputs.json](annotation_inputs.json) from the specified release. Keep the hashes, file names and LF endings. The archived controls are sufficient for the replay. No external acquisition is needed.
2. Check the control manifest and projection digests against the same index. Restore them under `XX/inputs/annotation_controls`. The projection contains no pair outcomes. The [projection source](annotation20.py) records the procedure for rebuilding it in the original licensed installation.
3. Run `python stability20.py annotation` and then `python conditional_sets20.py`. Use isolated private output roots. The latter validates both protein forecast packets, checks derivatives and within-group shifts, and completes 4,032 separate fits. Reuse the original sealed packets if platform-specific numerical differences prevent using fresh upstream digests.
4. To rebuild the aggregate tables from the full private collection run `python record.py "$XX/crossed" new_tables --upstream "$ANNOTATION_SOURCE"`. The last argument points to the private dependency directory. The [paired extensions](evidence/paired_extensions.tsv) contain both follow-ups. All earlier contrasts stay in [the original file](evidence/paired.tsv). Confirm the [expected receipts](evidence/receipts.json) independently of the code. The complete export now spans 26 signed studies, 220 estimate rows and 5,088 paired contrast rows. Repeated comparisons use shared observations and are not independent experiments.

## Graphs of observations with both sides held out

[Sixteen double-exclusion cells per repeat](DUAL_GRAPH.md) protect the compound and protein clusters of every scored pair. Six repeats, eight training conditions and 96 receipts per dataset give 768 fits per dataset. Each estimate uses the same source roster as the earlier double-exclusion studies. Repeated partitions reuse the same pairs. The uncertainty in the [BindingDB contrasts](evidence/dual_graph/bindingdb/comparisons.tsv) and [BioSNAP contrasts](evidence/dual_graph/biosnap/comparisons.tsv) describes sensitivity to the six partitions. It is not uncertainty over six new datasets.

| Source | Relation vs direct, AUROC change | Result after adding the two-start paired prediction | Comparison with the previous conditional predictor |
|---|---:|---:|---:|
| [BindingDB](evidence/dual_graph/bindingdb/summary.tsv), 14,928 | −.009838 [−.018349, −.001328] | .705793 | −.002741 [−.007181, .001700] |
| [BioSNAP](evidence/dual_graph/biosnap/summary.tsv), 9,766 | +.004488 [.001164, .007812] | .846976 | +.000926 [.000285, .001567] |

Relation means that observations exchange information with each other before the final readout. Direct means that the query reads observations without that step. The BioSNAP combined result has AP .858329, mean within-drug AUROC .821624 and mean within-protein AUROC .753632. BioSNAP uses sampled negatives. It does not test measured weak interactions. The BindingDB combined graph leaves the prior balanced conditional estimate .708534 ahead. The strongest pooled BindingDB policy is a different experiment. Do not interchange those decisions.

The [BindingDB index](evidence/dual_graph/bindingdb/index.json) and [BioSNAP index](evidence/dual_graph/biosnap/index.json) authenticate the additional files. Run `python -m unittest research.phase20.crossed.test_graph_tables` without private resources. Repeating training also requires the private research environment with the pre-existing study packets, the shared `competition/history_sets20.py` and the configured historical reference files. The repository preserves source and public aggregate evidence. Molecular inputs, fitted states and per-interaction forecasts remain private.
