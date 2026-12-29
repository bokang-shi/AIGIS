# Measured response and relative selectivity

These are development studies in the separate pharmacological output. They do not change nomination or the production list of ten targets. The question is whether a measured strong interaction scores above a measured weak one. The mixed analysis averages within each of 168 eligible approved drugs or 351 eligible receptors. A different test compares opposite target preferences between two compounds. An observation can belong to multiple endpoint subsets.

## Reproduce privately

Use Python 3.11 and the numpy, scipy, scikit-learn, LightGBM, RDKit, PyTorch and threadpoolctl builds in the release instructions. See [provenance](provenance.json) for program hashes, CPU and GPU requests, exact argument lists and dependency edges. The reference files hold no reusable model licence. The private runtime and the permitted public archive are required for numerical replay.

- Work in a private copy of the studies tree. Place its root, `modern`, `response`, `shape` and `native` on `PYTHONPATH`. The sibling [modern](../modern/) folder implements the Phase XIX helper functions. Three files substitute an explicit runtime root and pair the original signed source digests with the exported ones. They accept the same training archive. The study reproduces the 639,648 quantitative rows, five frozen reference matrices and the .8613957675 readout using those exports.
- Set `AIGIS_RUNTIME` to the private source root for local historical readers. `XX` denotes the Phase XX archive. `XXII` is the private current root. `SCR` is replaceable scratch. Supply the release and job identifiers, `UNIT`, `SLOT` and `THREADS` in a scheduled allocation. The `dose22.py` fitting code uses the historical D mirror beneath `XX/inputs/response/runtime`. Give inference the same 2,607 target ordering as the quantitative bank.
- Retain the measured-panel metadata and grading indices outside the repository. The two small private Phase XIX files are `modern/atlas_panel.json` and `modern/atlas_categories.json`. The separate receipt gives their checksums. The protein registry, spatial blocks, ligand fingerprints, source database, archived forecasts, external release and neural weights are also external.

## Execution order

1. Verify the existing Phase XIX D training bank and [identity and document exclusions](../modern/APPROVED_RESPONSE.md). The study reads 323,810 previously eligible molecular structures. No authenticated service, model fitting or discovery of missing historical material occurs during reporting. The trainer does not see response labels for the 573 approved comparison rows. The local `reference22.py` grader establishes five earlier forecasts, a history receipt and the private 9,837-address file.
2. Follow the [recipes](provenance.json). The `pMargins` and `pCouple` fits feed `pSliceA`. The `pEnd` and `pAlign` fits feed `pSliceB`. The dispatcher takes the task count, concurrent processes and threads per process before the program and arguments. Each ordinal, choice or reversal neural fit saves checkpoints and the full 573 × 2,607 × endpoint × output tensor. Three readers check SHA-256 for the checkpoint and forecast before reducing the forecast to the private comparison addresses. Run `drSeedA` after both ordinal and both turnover fits. Run `prScaleA` after all twelve arms and four seeds. Model selection here is exploratory.
3. Use the grader commands below, with fresh destinations. A signed readout must not be overwritten. The scoring driver checks the prior comparison values, handles ties, and records absolute and paired effects with the statistics used by the earlier protocol.

```sh
python grade22.py doseA pSliceA
python grade22.py focusA pSliceB
python grade22.py curveG cvReadA
python grade22.py strongG cSelTest cOrdTest cOppTest
python grade22.py replayG drSeedA
python scale_grade22.py prScaleA scaleG
python grade22.py multiG drGive1 drGive2 drGive3 drGive4
```

## Independent dose-series extension

`percent22.py` reconstructs the 639,648 quantitative records from the same ChEMBL 34 archive and checks them against the original bank. It adds a separate 129,871 percentage measurements on the allowed D roster. The 69,938 direct inhibition values and 59,933 residual-activity observations have opposite directions. Only the latter supply the uniform profiling arm. These observations have no standard flag. They all come from one study. We resolve each assay's concentration from the experiment description and convert residual activity to 100 minus the measured percentage. We do not treat an inhibition percentage as an observed affinity.

`anchor22.py` matches 1 and 10 µM in 135 non-approved molecules on 215 kinases. It averages repeated panels for the same target and dose. Six missing cells use the other available concentration for that pair. `paired_dose22.py` fits multi-output similarities, forests and a cross-fitted nonnegative stack with eight scaffold-group partitions. The optional second argument skips forests. The threshold channel is the indicator of inhibition above 65% at 1 µM minus the indicator at or below 25% at 10 µM. It is a preference signal. No concentration threshold defines an approved test label here.

```sh
python percent22.py
python anchor22.py
python paired_dose22.py twinsA
python blend_dose22.py twinsA twinsIssueA
python profile_grade22.py twinsIssueA twinsGradeA
```

The historical batch wrapper also checks the private four-file transfer manifest on a cluster run. Its digest is in the source. The reader issues complete forecasts and verifies regenerated matrices before grading. A condition using receptor-wise percentiles across multiple compounds is a cohort transformation. The other rank transforms use the full receptor vector of one compound. Label-dependent eligibility enters only during grading. No scores from DTA Atlas train, gate or calibrate these models. The overlap of the external method's own training records with the development panel remains unknown.

## Scope

This is research code. Readers that verify the archive intentionally fail when source inputs, historical card digests, evaluation axes or software dependencies are missing. Public software installation and inference examples use the release entry points. Neither this directory nor the public package includes the private inputs for these historical experiments.

## Historical concentration and percentage response

The [kernel protocol](LANDMARK.md) uses the same 639,648 concentration records as the historical response experiments. The auxiliary evidence comprises 59,933 two-dose observations and 50,499 other percentage responses. A percentage is modelled at its reported concentration. It is never substituted for an affinity. The full molecular bank has 328,029 training addresses after combining the sources. Historical quantity records and the percentage reports can share a compound.

The [execution inventory](kernels.json) gives argument lists, checksums and run dependencies for the completed seed. The private amount archive is built from the authorised assay descriptions with [amount22.py](amount22.py) and [read_amount22.py](read_amount22.py). Run the bank builder in its historical environment, followed by the molecular projection, CPU learners and issue readers in the specified environment. The physical allocation is separate from the numerical method. A CPU learner uses the projected coordinates. The bit-input GPU study uses a different representation.

- The 960 coordinates consist of five separately fitted 192-component views. Each uses 768 historical references. Model selection does not use the receiving measurement mask during a fit.
- The network learns four endpoint channels. The interval likelihood respects censoring. Matched sign pairs and opposite preferences receive their own loss terms. [Model implementation](field22.py) · [Loss and history reader](fraction22.py)
- The archive retains model and optimiser state at epochs 2, 6, 12 and 18. A separate process verifies the checkpoint and the complete 573 × 2,607 × 4 × 3 forecast before using the 9,837 evaluation addresses. Identify the single exploratory start separately from repeat experiments. An endpoint head used as a ranking feature does not validate its quantitative calibration.
- The alternative [propensity study](propensity22.py) learns a molecule-level signal and receptor residuals separately. [project_level22.py](project_level22.py) recombines those signed forecasts on the common axes. Its results and training resources are distinct from the joint concentration model.
