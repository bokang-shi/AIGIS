# Matched support omissions on BioSNAP F5

## What the study measures

The intervention changes which training proteins can supply information to a queried receptor. The number of eligible training records, the receptor-degree histogram of each omitted block, objectives, seed count and query-specific training exclusions remain fixed. The aligned blocks intentionally retain, incidentally retain, or usually remove the closest training receptor. The latter group is a stress test for transfer. A protein family here means an affinity-defined neighbourhood. No named family or taxonomy was used.

A positive is a published association. A negative is a sampled pair with no report, including pairs that look similar to positives. Positive predictive value here measures the composition of reported calls. The experiment cannot determine whether a biochemical measurement is weak or the pair is truly inactive. Every comparison uses the already inspected unseen-protein development material. The independent evaluation boundary remains closed.

## Eligibility and clocks

The receptor to score is excluded from supervised fitting and the reference evidence bank of every matched model. An eligible model contributes its raw margin to precisely one of five folds per assignment. With three assignments and three fixed starts for each objective, every input gets nine margins per objective in each arm. This avoids giving training-unseen proteins more experts than validation proteins. The validation set still differs from assessment. Of 2,768 validation records, 2,767 refer to proteins elsewhere in the training pool. All 5,340 development assessment records refer to the 436 unseen proteins. The training pool has 19,375 records on 1,744 proteins. Each actual fit uses 15,500 records.

Sequence alignment, domains and the sequence kernel determine the weighted support graph. Reseating equal-degree proteins shifts many neighbours together. Other edges and the sign distribution of the omitted records can also change. A contrast estimates the consequence of the assignment mechanism. It cannot isolate the causal contribution of a single nearest edge.

## Scores and calls

The main ranking score takes the arithmetic mean of all eligible raw margins from both heads. The primary classification score subtracts one population standard deviation from each head’s mean and keeps the smaller adjusted margin. A monotone sigmoid follows both rules. These values do not estimate an experimental probability or a confidence interval. The degree-conditioned negative controls, within-start and across-block decompositions, both single heads, methods borrowing a prior full-reference score and combined summary scores remain secondary.

The original rule chooses the highest score cutoff attaining maximum Matthews correlation on the official validation data, including all boundary ties. This comparison has no fixed call budget. The separate workload comparison retains exactly 1,629 calls or a predeclared alternative quota. Fractional inclusion is confined to a boundary tie. Workload alternatives are 1,335, 2,670 and 2,338 calls. The latter maps 1,212 Komet validation calls to the larger development population. The ligand-frequency analysis counts historical records of the exact ligand after excluding every record of the query receptor. It compares two different operating rules.

1. Use the Komet validation call count in each frequency bin to choose a score order statistic separately for each method. Recompute the highest qualifying cutoff for Komet too. This can change its application calls because different bins have different gaps around the global cutoff.
2. Reproduce the numbers Komet issued in the application bins under its usual validation-MCC rule. The resulting quotas of 42, 221, 515 and 851 use scores alone. This is a workload diagnostic.

## Calibration

For each class, compare a query with that class in the validation sample. Count non-report scores at least as large as the query and report scores at most as large. Add one to numerator and denominator for each class. A class is retained when its p-value strictly exceeds the chosen tolerance. If no calibration example of a class exists, retain that class. A singleton report is an unambiguous positive assignment under this particular rule. Return both, neither and singleton non-report counts as well. A tolerance of 0.05 is primary, with 0.02 and 0.10 as sensitivities. The paired record dependence and population shift preclude a coverage guarantee. In particular the exposure-zero bin contains only 36 calibration non-reports, making its non-report p-values coarse.

## Uncertainty

The paired metrics use first-order changes under observation weighting, grouped by molecular connectivity and by receptor. The two marginal variances are added, with a finite-group correction on each axis. Within-axis concordance is a macro average over groups with both classes, counting score ties as half correct. Its second axis aggregates derivatives over the opposite identities. The estimates are conditional on these fitted scores and operating points. For fixed workload, 4,096 paired product resamples draw drug connectivity groups and protein groups independently, reuse both sets of counts across methods, and reconstruct each score prefix at the same sample fraction. The percentile intervals are sensitivities to sampling. Prior model selection, overlapping training data and reuse of this development panel limit extrapolation. No multiplicity correction was applied.

## Reproduction

The private operator verifies each development binding against its SHA-256 root. Only pre-approved training records and their input matrices are needed for the 270 new fitted models. The 2,768 validation outcomes are used locally for decisions. The private legacy score tree supplies earlier comparison vectors with their original locks. The reviewer requires the new decision digest before opening the one reviewed application file.

* `inputs_family22.py` and `assignment_family22.py` define the input packet and nine assignments.
* `driver_family22.py` and `learn_family22.py` build 45 cells, checkpoint each learner, reload every model and verify exact scored-row coverage.
* `retrieve_family22.py` retrieves the aggregate margin cube, design records and run receipts. The local replay reconstructs assignments, checks each exposure histogram and confirms every margin digest.
* `locks_family22.py` seals scores, validation-MCC cutoffs, frequency bins, call memberships and class-conditional p-values.
* `review_family22.py --seal <digest>` emits the development tables. Add `--bootstrap` for the separate fixed-work intervals. The original lock is immutable.
* `proof_family22.py`, `proof_rules22.py` and `proof_review22.py` exercise train/reload, tamper detection, exposure matching, calibration ties and inference from made-up outcomes.
