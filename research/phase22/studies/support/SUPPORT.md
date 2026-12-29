# F5 · inductive support learning on the same legal training budget

This campaign addresses the remaining validation-MCC precision deficit against three-start Komet on the previously reviewed BioSNAP unseen-protein development experiment. It classifies database reports against sampled non-reports. No sampled row is treated as a measured inactivity. The original threshold, score vectors and release configuration remain intact.

## Pair eligibility

Reuse the checksum-protected archive with the 19,375 training outcomes, 12 similarity matrices, connectivity groups, paired entity positions and assignment hashes. No validation or assessment outcomes reach the learning host. Preserve the exact previous 25 outer blocks of 775 training rows each. For each scored protein, train on the other 18,600 rows. Every validation and assessment pair receives six scores, exactly two objectives with three starts each. Every model, support token, summary, learned transform and auxiliary supervision omits the whole block containing the receiving receptor. Model fitting examples within the 18,600 also omit their entire query receptor from their own support extraction. No row is allowed to depend on a second query or its opportunities. The panel has 2,768 validation and 5,340 assessment pairs. The 436 assessment receptors have no training labels.

The earlier near-complete experiment's large-bank-only margin has the same outer blocks, the same 18,600 eligible examples and six model evaluations. Retain that comparison separately. Komet uses its own historical training policy and the inherited validation threshold rule. This is common evaluation and a common nominal source pool, without a claim that all compared models have identical features or see identical validation receptors during fitting.

## Mechanism

The new model pools the original support examples rather than learning another boosted tree on the old summaries. For a proposed ligand and receptor, retrieve up to six earlier training edges of each class by each of four relations.

1. Same molecular connectivity, ordered by biological affinity.
2. Joint ligand and sequence or domain affinity.
3. A chemical-neighbourhood emphasis to limit overly broad protein transfer.
4. A protein embedding neighbourhood with a chemical requirement.

The other three searches exclude matching molecular connectivity. Each support token retains the five individual chemistry similarities, seven separate receptor similarities and the historical donor frequencies. Support for a donor molecule excludes every row on the current receiver protein. Token scoring learns how much to trust each channel for the current evidence context. Positive and sampled sets are reduced separately with attention. The resulting vectors, their differences and interactions, and the query's concentration summaries feed a shared decision network.

Compare ordinary binary cross-entropy against a conditional objective that supplements pointwise supervision with comparisons within a molecule and within a protein. In the latter, emphasize sampled rows the current model rates as reports. Keep all starts, use fixed schedules, checkpoint every fit and independently reload each network before accepting its issued margins. A protein's score never uses the observed outcome of that protein. Large temporary arrays remain in memory or scratch. Store fitted weights, normalization, scores, exact assignment and receipts persistently.

## Registered readout for this development round

The primary neural policy is `network_lower`, the lower of the two objective means after subtracting one within-objective population standard deviation, followed by a sigmoid. The primary complement `combined_lower` gives equal margin weight to this estimate and the same-coverage older boosted-tree lower rule. Compare arithmetic mean margins, less conservative pooling and each objective separately. A variant that includes the older model is a larger ensemble. Report it separately from the six-call comparisons.

First seal every validation and assessment score and every cutoff. Select the highest threshold attaining maximum Matthews correlation on the 2,768 validation rows, including complete tie blocks. Compare precision, recall, calls, MCC, ROC AUC and average precision against the three-start historical Komet vector and the principal AIGIS references. Report a matched workload of exactly 1,629 calls with fractional tie boundaries as an additional diagnostic. Also compare precision at the retrospective point of 1,540 cumulative reports. The latter uses assessment labels and is not an operating rule. Retain the inherited 25% and 50% call budgets and subgroups by molecule frequency or receptor affinity.

Estimate nominal paired intervals using molecular connectivity and protein grouping. Show threshold re-estimation as a separate sensitivity. Include the historical 1,594 reports in 1,629 calls from A and the earlier unmatched D precision as separate references. Preserve failures, exact class counts, thresholds, rows and any departures from this protocol. The previous biological controls motivated these hypotheses. The reviewed development panel is not a new independent evaluation.
