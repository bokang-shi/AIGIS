# Broader reference learning on the parent-excluded D comparison

## Question

Can a specialist for ligands with many reported targets improve first-rank recovery without losing other targets? The earlier reporting-breadth head learned from just 692 profiles with at least five reports. That head improved the first-hit count on the previously reviewed panel but lost first hits in the historical development folds. Use the larger, disjoint D training bank to learn report sets directly from chemistry. The central test is whether modelling the *dependence* among reports helps when no single report is available at prediction.

## Eligibility

Use exactly the approved D core from the earlier ChEMBL 34 matched PPB3 exercise. The reference uses the original active annotations, IC50, Ki and EC50 in the historical nominal 10–10,000 nM range, with original filtering. D removed the parents of the 100 and 1,170 probes by connectivity. No application record may enter the reference. This is a parent-exclusion experiment on a frozen ChEMBL version, with no prospective date claim. Do not augment it with later releases, extra evidence, assay history, broad catalogues A/B/H, released web weights, structural metadata, query-specific choices or independent panels. Retain the 8,336 mixed ChEMBL target axis. This is not the human-only system.

Use the 848,253 D reference molecules and exclude the entire 13,824 grouped development set from the network training population. Training takes every profile with at least five reports (38,904, with 384,904 associations) plus a random sample of 19,452 singleton and 19,452 two-to-four-report profiles from the eligible pool, without replacement. Seed 941703. Keep the five frozen packed ligand fingerprints only. Retain 64 indexed historical nominations per query as an output filter. The transported packet includes no drug names, structure strings, grouping assignments, application outcomes or development outcomes. No application or development example supplies even an unlabelled pretraining observation.

## Matched learning

Use five controls with three independent starts. The first two share a single unconditional logit head. One reweights by the original D population frequency of each of the three report-count classes and the other fits the balanced sample directly. The third adds a target decoder conditioned on reporting class. During fitting, only the decoder receives the true class. The molecule encoder predicts class weights from structure and integrates all three decoders during prediction.

The fourth and fifth add training-only masked set reconstruction. Hide a random subset of a multi-report ligand's recorded targets. A second pass incorporates the visible reports and tries to recover the rest. A paired placebo uses visible reports from another training ligand with the same profile size wherever possible. Neither task supplies any target identity to the molecule branch at issue time. The same architecture and initialisation procedure is used for paired experiments. The real and placebo branches differ only in the additional training context, conditional on available donors. Check the rate of reassignment.

All models share the same fit population and labels. The trials use CPU training only. Preserve matching checkpoint states, safeguards against interrupted writes and numerical audits. Predictions use an average over fixed snapshots followed by averaging over starts. No selection of checkpoints by application or development labels.

## Ranking and review

The primary policy combines the masked set model with the ordinary Phase XVII display score, weighting the standardised new score one quarter. Restrict to reordering the ten historical admissions and retain the historical positions of nominees unsupported by the training sample. Apply the same policy to all controls. Compare a free ten from the same 64 nominations and fixed-set candidate-only rankings as sensitivities. Include the historical Phase XVII, Phase XX and already issued reporting-breadth policies without alteration.

Select a separate development policy without application outcomes. Preserve the Phase XVII fallback unless a candidate meets the original operating safeguards on the 13,824 development queries. Report results by the original four disjoint roles, profile breadth and historical similarity. New standalone network scores use no development labels. Existing historical ranking scores and the previous reporting learner use their recorded out-of-fold procedures. A separately learned integrator, if used, must respect those same group roles and report held predictions. Record policies, data and source digests before the common read of the same previously inspected 100 cases. Preserve the 1,170-case extension and every reserved challenge. Compare paired discordances, bootstrap uncertainty by scaffold and the sensitivity of the apparent winner to searching several policies.
