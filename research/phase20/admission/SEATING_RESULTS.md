# Historical response assignment and later measured signs

A weak molecular signal survived one stringent control. Within the same measured protein and chemical group, the fitted interaction ranked a known active above a known weak in **54.01%** of comparisons, averaging groups equally. When we scrambled signs on the document-matched part of the training data and left every other response untouched, the result was **52.85%**. The difference of 1.16 percentage points is compatible with a small contribution from historical molecular specificity. The document-matched data alone gave an inconclusive result. The study cannot establish that new targets can be retrieved.

## Who and what contributed

* **Fit.** Only date-screened historical C and P23 measurements through 2023 on the Original human catalogue were eligible. Chemical aliases were merged and contradictory signs dropped. B-only registrations, W proxies, current responses and independent evaluation cohorts were excluded. Unmeasured cells contributed no sign, loss or negative example. Under the [exact-margin construction](CYCLE.md), only measured edges that could change signs while preserving all required counts entered the primary regression. We removed additive molecule and receptor effects and fitted interactions on [256 historical fingerprint landmarks](CYCLE_LOSS.md).
* **Score.** The [standalone model](seating_api20.py) returns an interaction term for any authorized molecule and each represented protein, including previously untested pairs. It never infers whether the pair has been assayed. It abstains on proteins without a coefficient. Values are neither calibrated binding probabilities nor full-catalogue top-ten predictions.
* **Grade.** The later Original development panel contained 18,323 eligible molecules after one identity veto. The 31,224 signed pairs involved 18,049 molecules and 703 proteins, with 18,125 active and 13,099 measured weak. The main scoring support covered 28,094 pairs, including 15,871 active and 12,223 weak, from 15,912 molecules and 563 proteins. The remaining 3,130 measured pairs were unsupported. Unmeasured pairs were never graded. No current assay outcome entered model fitting. This is a familiar retrospective panel with chemistry exclusions, not a common calendar test.

The primary statistic is the average AUC over mixed protein × development chemistry group strata. Ties receive half credit. Sectors and tasks follow the [reader plan](SEATING_READ.md). In the pooled comparison, the 108,967 possible active/weak comparisons form only 529 mixed strata in 54 family components. Intervals use cluster sums with a Student multiplier and finite-block correction. They condition on the chosen fits and controls, omit model-selection uncertainty, and do not jointly account for chemical and protein dependence.

## Changing available training data

For each design compare the genuine assignment to the mean of 18 separate label reassignments and refits. Every control preserves the measured addresses, ligand and receptor active totals and weak totals. The document variants preserve these counts for each source × document × archived endpoint class × receptor as well. A shared class is coarser than a matched laboratory protocol. The draws satisfy exact constraints but do not represent uniform random samples over all feasible assignments.

| Historical fit | Measured rows | Ligands | Proteins | Later supported pairs | Mixed strata | Genuine | Control | Difference, family-block 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled | 172,967 | 46,493 | 1,119 | 28,094 | 529 | .540146 | .502551 | +.037595 [.024402, .050788] |
| Document | 44,348 | 9,584 | 772 | 23,855 | 446 | .510141 | .500823 | +.009318 [−.012571, .031206] |
| Document excluding largest source paper | 27,731 | 9,504 | 706 | 22,862 | 430 | .518464 | .500530 | +.017934 [−.008384, .044253] |

The pooled controls ranged from .479567 to .528557. Removing any one family component left at least +.032061. Blocking instead by chemistry group gave [.013207, .061983]. Common coverage of 22,862 measured pairs on 407 later proteins reduced the pooled advantage to +.031184 versus +.005199 for the document model. Restricting to the document population changes both support and training volume. One document supplied 16,617 responses. Its [omission](SEATING_OMIT.md) removed the corresponding supervised evidence, while preserving the original unlabeled molecular basis.

Among distant cases with maximum same-protein historical primary-fingerprint similarity below .3, the pooled difference was +.024040 [−.006604, .054684]. For .3 to below .5 the difference was +.032592 [.001304, .063879]. At .5 or above it was +.026598 [−.008997, .062194]. The bins had 287, 230 and 99 mixed strata, respectively. A receptor × group can occur in more than one bin. A benefit for distant chemistry is uncertain.

## Changing signs while keeping all 172,967 training measurements

This [follow-up](SEATING_LOCK.md) kept every training and assessment address, the penalty and the molecular representation identical. We used the 44,348 document-matched rows as a subset D and altered only the indicated signs. Each row compares 18 fits to the same .540146 genuine estimate.

| Changed subset | Constraints | Mean number of signs changed | Control | Difference, family-block 95% interval |
|---|---|---:|---:|---:|
| D | Document plus ligand and protein margins | 7,894 | .528520 | +.011626 [.003110, .020141] |
| D | Ligand and protein margins | 10,171 | .529201 | +.010945 [−.001302, .023192] |
| Outside D | Ligand and protein margins | 29,468 | .520715 | +.019431 [.006868, .031993] |
| D and outside separately | First and third together | 37,362 | .507384 | +.032762 [.019793, .045731] |

For document-constrained changes on D, every draw retained the document margins. Control scores ranged from .515098 to .535713. Removing any one protein left at least +.009256. Removing any one chemistry group left at least +.009878. The chemistry-block interval was +.000950 to +.022301. Fitting the complement allowed changes on 121,029 measured edges. The combined control used linearity of the fitted coefficients and matched a separate direct refit within tolerance on one draw. The distinct constraints permit different numbers of changes. The contrasts are not additive effects of specific sources.

## Alternative explanations and limits

Among 109 protein pairs with opposing preferences on different molecules, the pooled model correctly ordered the cross-molecule difference .663435 of the time versus .546091 under the pooled controls. Requiring the same chemical group reduced the result to .556656 versus .494999 over 73 mixed pair × group strata, with difference +.061657 [−.029288, .152602]. The same-group contrast for the document-constrained change on D was +.027173 [−.005888, .060233]. The document-only fit reached .518821 versus .531978 across 95 unrestricted pairs. The absolute number of crossed comparisons greatly overstates the independent evidence.

Across proteins measured for the same molecule, the pooled advantage was +.160186 [−.002967, .323340] over 5,448 mixed molecules. The document-only version gave −.029984 [−.105373, .045405]. These results do not warrant an admission rule. Historical reporting, chemical relatedness and shifting assay design remain plausible explanations. For direct tests without own-protein evidence, see [omitted families](CYCLE_RESULTS.md).

## Reproduction and aggregate data

The design, source and readers are [training populations](SEATING.md), [historical construction](seating_source20.py), [solver](seating_fit20.py), [assessment](seating_read20.py) and [fixed-support assessment](seating_condition20.py). `SEATING_AGGREGATE.tsv` contains only aggregated preference and quartet results. `study` rows change historical populations. `fixed` rows keep the pooled population and change only the designated subset. `series` means protein × chemistry group, `opposing` indicates any crossing and `same` requires the same chemistry group. `common` compares identical later pair coverage. `weighted` uses the number of comparisons, while `genuine` and `matched` weight strata equally. Empty intervals indicate that the reader did not estimate them.

| Private artifact | Job | SHA-256 |
|---|---|---|
| Historical registration | 346124 | `5306007a2cdfbac60800f14d76f5f0c34d68671183210cbf71115171e084908d` |
| Signed model release | 346141 | `3983f9a730ea69963a993efc4f7855da5721104f4ae8a392d72545ff41598e80` |
| Population assessment | 346157 | `d139bd926fbcd28045476e10c1854d2aecef4c4c9ae737a9a87e789cbd7c4158` |
| Fixed-support assessment | 346200 | `6b0d7e4bd5aaf403ee8a7dfdb419169c095f756b469d96c4b43c94be75e693c1` |

Jobs 346130 and 346134 produced the separate population controls. Job 346179 refitted the partial controls. The public aggregate table has SHA-256 `46bd3d5302f30f97553b0fe8be1324619971543aaa97e98136efaff829e3f6a3`. No per-query rankings, molecular records or fitted weights are included.
