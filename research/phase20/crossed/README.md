# Predicting a new compound and a new protein together

An association model can improve at pooling records while getting worse at choosing a protein for one molecule. The crossed studies preserve both questions. Every test cell removes **both** its drug partition and its protein partition from the fitting set. The two source panels are BindingDB development (14,928 measured records) and BioSNAP development (9,766 records, including sampled non-reports). Neither is the independent challenge. No hidden challenge records or credentials are included here.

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
| BioSNAP | XVIII · initial | .825306 | .842796 | .794173 | .735741 |
| BioSNAP | XIX · midpoint | .840591 | .853307 | .814964 | .746568 |
| BioSNAP | examples_a · joint_plus | .845604 | .857325 | .820035 | .753131 |
| BioSNAP | examples_a · aligned_increment | .846050 | .857508 | .819967 | .752973 |

The [estimates](evidence/estimates.tsv) identify the first named analysis for each study and the exploratory alternatives. The two attractive BindingDB alternatives exploit different contributions. The high pooled variant improves AUROC by .003287 relative to the midpoint (approximate 95% interval −.002307 to +.008881). The conditional variant improves within-drug discrimination by .006518 over the previous balanced score (−.009412 to +.022448). A reassigned control still reaches .697106 AUROC. The high pooled score cannot establish that the aligned information caused this change.

The stronger BioSNAP exploratory result differs from the midpoint by +.005459 AUROC (+.002788 to +.008129) in the same direction in all six allocations. More directly, `joint_plus` versus `shuffled_plus` improves AUROC by .001844 (+.000725 to +.002963) and within-drug discrimination by .004527 (+.000818 to +.008235). This is an incremental comparison on a fixed base, with other sources of biological information retained. It does not isolate the effect of removing all biology. The model predicting signed individual evidence hurt the corresponding BindingDB comparison.

[Paired effects](evidence/paired.tsv) use the analytical, two-axis clustered procedure in [score20.py](score20.py), retaining paired dependence across the six allocations. These intervals are conditional on the fitted systems and the development sample. They do not incorporate all model selection, refits or source shifts. A sampled BioSNAP non-report is not a measured weak interaction. The independent 1,779-pair BindingDB evaluation stays closed.

## Reproducing the research

This directory contains the scoring and training code used in the analyses plus historical prerequisites from the previous phase. Some earlier libraries also define their own experimental entry points. The following list specifies the ones used here. Keep LF line endings and assertions enabled. Use Python 3.11, NumPy, SciPy, threadpoolctl, LightGBM 4.6, PyTorch with CPU support and a C++ compiler with OpenMP. Run computational work only on allocated workers, with one BLAS thread for each subprocess and `THREADS` no larger than the allocation.

1. Use a private copy of this directory. Set `CZ` to the cold-start input root, `XVIII` and `XIX` to the authenticated archive roots, `XX` to the current persistent research root, `SCR` to the regenerable working root and `TMPDIR` to an isolated build directory. Set the worker identifier in `PBS_JOBID`. Never put query histories, compounds, row mappings or models into the checkout.
2. The [input index](evidence/inputs.json) uses those variable names as prefixes. Restore exactly the three signed sidecars listed there from the private preparation release into the private code copy. The mapping allows a single unambiguous sequence match per receptor. For the actual analyses, use `prepare20.py` to verify the published feature definitions and privately materialise both array banks. The prior authorised report in `XIX/workstation/results/crossed/nearby01/report/<dataset>` supplies the historical reference forecasts. Each file must match the parent receipt. `reference19.py` supplies the pack reader. Its separate historical reconstruction routine is outside this replay.
3. Run `python series20.py bindingdb biosnap` for the [chemical series comparison](SERIES.md). Run `coexposure20.py` and `trails20.py` with the same two arguments for [auxiliary reporting](COEXPOSURE.md) and [three-link paths](TRAILS.md). `repeat20.py` uses the coexposure report for the [repeated path study](REPEATED.md).
4. `python compose20.py` recombines the signed series and repeated-path results. `examples20.py` takes a single dataset argument to fit the [individual-example model](CONTEXT.md) on the recombination. `preferences20.py` uses the corresponding signed individual-example report to train a [contrast model](PREFERENCES.md) on each dataset. Use the corrected, wide integer class counts included in this source. The archive excludes the preliminary failed runs.
5. Inspect `XX/crossed/<study>/report/<dataset>/verified.json` against [the private report index](evidence/receipts.json). Its per-job model records identify the training partitions, prediction digests and model receipts. Fitted parameters and forecasts are stored below `XX/crossed/<study>/fits` and `XX/models/crossed/<study>` as appropriate to the method. The composition step reuses previous records without another fit. The number of manifest records is not the model count.
6. Run `python record.py "$XX/crossed" new_directory` to extract the three redacted summary files. This reader needs the signed report and four aggregate tables per panel. It imports no datasets or models. The separate input index records the version of each private prerequisite. Run `python -B -m unittest -v test_research` from this directory in a numerical environment to check synthetic partitions, ties, the candidate set and signed readouts.

**Replay boundary.** Downstream code pins parent reports by byte digest. The signed snapshots include run metadata, and new hardware and refits can change model digests. To replay descendants exactly, restore the listed parent assets and original reports. Use a separate output root for refits, compare memberships, forecasts and performance, and record a new lineage with its own explicit hashes when changing parents. Keep the original receipts. Never suppress a verification assertion to make a new run resemble the signed one.
