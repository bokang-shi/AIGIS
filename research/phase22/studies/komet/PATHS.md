# Can historical interaction paths predict a held protein?

The earlier degree study’s standalone graph-only correction recovered 1,584 reports at a cost of 1,629 calls. Its ranking was similar to the historical multi-model combination at that workload. Its overall ranking and probability calibration remained weaker. This follow-up isolates how much the reported edge pairing contributes and whether longer paths add information. Its hypotheses were chosen after prior development findings. They do not supply independent confirmation.

## Conditions

Reuse exactly the training roles and 16-context integration from [the degree study](DEGREE.md). Omit both the receiving and corresponding donor protein groups before forming every graph or support measure. Keep the 25 training sets, 19,375 available training outcomes, two outcome classes, 2,768 validation records, 5,340 reviewed development pairs, 96 rounds, seeds and threshold and budgeting rules unchanged. No software route consumes these experiments.

Within each reference, form separate bipartite graphs for reports and sampled non-reports. A vertex is a stored molecular SMILES or a training protein sequence. Aggregate repeated edges by count. The projected ligand or protein similarities are the same fixed mixtures as in the degree study. No held protein contributes a training edge.

## Representation

Write Y for the count matrix within one outcome and m for the number of training rows. D and T are the diagonal matrices of endpoint degrees. Remove isolated vertices. Define P = D⁻¹ᐟ² Y T⁻¹ᐟ². For each query, form vectors of similarities to the participating ligands and proteins. Use each vector first at power one and then at power four. For each power, retain the logarithm of one plus each degree-weighted similarity sum. Separately divide each vector by its Euclidean norm, with a 10⁻¹⁴ floor, to obtain x and z.

The direct score is xᵀPz. A three-step walk is xᵀPPᵀPz. A five-step walk continues twice more. For each length include a centred counterpart. The common stationary component is (xᵀ√d)(√tᵀz)/m where d and t are the degree vectors. This rank-one component is the expected one-step score under uniformly permuted receptor endpoints. It need not equal the expected longer walks.

Also form three- and five-step walks that forbid an immediate return to the previous vertex. Initialise the message on edge (i,j) to xᵢPᵢⱼ. On reversal multiply each edge weight by the sum of incoming messages at the departure vertex minus the message from the edge itself. Alternate sides at every step. Accumulate at protein endpoints and multiply by z. Parallel copies do not bypass the vertex-level restriction. These walks can revisit earlier vertices after a delay. Compare every recurrence against explicit enumeration on a synthetic graph containing repeated edges.

In the control graph permute receptor endpoints within each outcome and bank using the same assignments as in the degree study. Verify each ligand and receptor degree exactly. The number of distinct edges can change. Keep all test vectors and model settings the same.

## Comparisons fixed for this follow-up

All learned arms use 75 independent fits, one for each of three starts in 25 receiving cells. Biological and chemical information enter the bipartite models through fixed similarities. An arm without legacy scores is a new trained model, not a parameter-free heuristic.

- **Primary pairing test.** Compare `graph` with `null_graph`. Both have the 96 symmetrised degree fields, without the 38 AIGIS reference fields or offset. Only the edge pairings in the supplemental evidence differ. The all-record, other-connectivity, report-only, sampled-only and expectation-only controls are `graph_one`, `graph_other`, `reports`, `sampled` and `expected`. The report-only and sampled-only restrictions apply to features. The supervised fit uses both labels.
- **Primary longer-path test.** Compare `dual_walk` with `dual_control`. Both receive the complete original 134 dual inputs and offset, plus the stationary and one-step graph scores. Only walks of length three and five switch to permuted endpoints. Compare `graph_walk` with `graph_control` analogously without the legacy fields or offset.
- **Modal controls.** `chemical` sees only chemical endpoint density and `receptor` sees only training-protein density. Each includes both outcome classes. `margins` combines both marginal descriptions without joint edges. The chemical arm still uses reference sets defined by the receiving receptor assignment. The receptor-only scores must tie exactly across queries to one held receptor. Its within-protein order is therefore an explicit chance control.
- **Walk controls.** `one` retains the direct term, its centred counterpart and the stationary value. `return` adds ordinary three- and five-step walks. `nonreturn` adds only the non-immediate-return walks. `walk` combines the two. `null_walk` permutes receptor endpoints in all path terms, including length one.
- **Consistency and operating choices.** `dual` and `graph` must match the prior study exactly. `dual_probability` fits the combination of log loss and twice squared probability error. The two lower estimates use one weighted standard deviation of the context margins. `graph_blend` averages graph, walk and graph_walk. `dual_consensus` averages dual, dual_walk and dual_probability. These ensembles cost more than an individual arm.

Use each score’s own unchanged maximum-validation-MCC cutoff, then fixed opportunity counts, rank metrics within both mixed axes, and report-sampling calibration. Estimate paired uncertainty over the shared molecular and receptor groups. The lower-precision variants cannot be called precision wins simply because they recover more reports.
