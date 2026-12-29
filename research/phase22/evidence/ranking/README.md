# AIGIS Phase XXII development ranking record · 29 December 2026

This record follows the first ranking release. The new interventions are experimental. They do not change any production asset. All results were selected or inspected on development data. No reserved evaluation was used.

## Original fixed benchmark

The 21,856-molecule forecast has 18,164 molecules with at least one active association. MAP@10 and Hit@1 are defined on those positives. Active and measured weak counts cover all 21,856 queries. An unreported interaction is unknown. Pair concordance treats two omissions as a tie. Only the 18,323 eligible later molecules can change. The 3,532 earlier answers and one protected later answer stay fixed. The active catalogue for these experiments contains 2,117 assay-supported receptors.

| Mode | Rule | MAP@10 | Active / weak change at 1 | Active / weak change at 10 |
|---|---|---:|---:|---:|
| Independent | incumbent | .771439 | 0 / 0 | 0 / 0 |
| Independent | challenge + companions | .776792 | +118 / −4 | +57 / −1 |
| Independent | challenge + W tail + companions | .776780 | +118 / −4 | +55 / −117 |
| Joint | incumbent | .811315 | 0 / 0 | 0 / 0 |
| Joint | endorsement + companions | .821524 | +201 / 0 | +178 / +1 |
| Joint | endorsement + W tail + companions | .821516 | +201 / 0 | +177 / −160 |
| Joint | relaxed endorsement + companions | .821605 | +202 / +1 | +178 / +1 |

The three-intervention Independent gain is +.005342, nominal 95% clustered interval [−.003128, +.013812]. Joint gains +.010201 [−.007024, +.027426]. The estimates use the original chemical groups. They do not adjust for exploring multiple interventions. A large part of each gain comes from group 7 and the P10721 comparison. After removing every later group with an active P10721 label, 14,386 later positives remain and the gains are +.001304 and +.001721. Removing groups 2, 7 and 27 together instead leaves +.000079 and +.000587. These are concentrated improvements. A fresh-query system still needs its own evaluation.

[Original table](original.tsv) preserves each stage. The leader comparisons use independent specialist menus and historical signed evidence. The Joint route also requires distinct unlabelled chemical peers. The W tail substitutes only well-supported alternatives in positions 6–10 of its incoming list. The last step admits up to two co-active partners of the first prediction. The disjoint ledger excludes cross-cohort aliases. The series variant also excludes shared Murcko cores from this ledger. Neither changes the training population of older predictors. The optional W tail uses the same frozen disjointly trained weights for both variants.

## Why biological corroboration helps

The leader-conditioned partner step combines historical ligand coactivity, global, domain and regional embeddings, and sequence or physical interaction support. It is transferable as a receptor ledger. After challenge and W, the added sums of AP@10 are +12.10 Independent and +21.85 Joint. Divide by 18,164 for the full benchmark increment. Restricting the rule to historical coactivity alone gives +1.22 and +10.55. Biology ranking alone with the same per-source slot counts gives +8.07 and +14.27 and increases measured weak returns by 35 and 85. The combined rule adds just 3 and 1. The quota controls condition on information from the combined rule. Unrestricted biology-only admission is harmful. The older sequence and physical-interaction gate also matches the combined AP gain. The evidence supports a corroboration mechanism but cannot establish a unique cavity contribution.

Of 256 support-stratified receptor reassignments, 225 Independent and 233 Joint controls made no edits under the strict gate. With the original source quotas and historical eligibility held fixed, 7 of 256 reached the aligned gain for either mode. These are descriptive sensitivities. The nearest-similarity <.4 group gains +7.89 / +17.24 AP points. The ≥.6 group loses 2.06 / 1.83. A multi-active TEAD cluster contributes +8.32 / +16.43 and shares historical support in one paper. Regional embeddings denote geometric hypotheses.

[Arms](companion_controls.tsv) · [Exposure and support](companion_exposure.tsv) · [Reassignments](companion_reassignment.tsv). The route ending in “alone” starts at the incumbent. “Together” starts after challenge and W. Exposure classes use the supplied molecular similarity, separate cutoffs .4 and .6, and either the leader's historical support or minimum measured-active support. The latter is for evaluation only. The low support band is at most 25. Subsequent bands are 26–100, 101–500 and 501+.

## Matched biological attribution in Joint Prediction

The WaveFit study reuses matched role-specific full-catalogue refits and crosses 12 recipient forecasts by 12 peer forecasts with chemistry-only geometry fixed. There are also 12 Independent references. This is a mechanistic test on 18,323 later molecules with 14,631 positives. Its score scale and training setup differ from the incumbent.

With assay information present, aligning biological features instead of reassigning them increases Independent MAP@10 from .617169 to .628544 and Joint from .644103 to .661873. With the recipient already aligned, aligning the peers adds +.012319 [.004465, .020174]. The extra contribution in Joint over Independent is +.006395 [.002358, .010432]. The total Joint comparison adds 202 first active calls and removes 46 first weak calls, but adds 530 active and 413 weak calls at ten. The comparison with assay alone is weaker. [Scores](wave.tsv) · [Paired contrasts](wave_contrasts.tsv) · [Subgroups](wave_strata.tsv). In these tables “union” combines matched assay and biology, “null_union” uses reassigned biology and the same assay channel, “panel” is assay alone. The left term in each comparison is the test. “Both” aligns recipient and peers together. “Peer_given” changes only peers with the personal arm already set to the test. “Total_increment” subtracts the Independent difference from the Joint difference. WaveFit novelty cutoffs are .5 and .7, distinct from the companion study. Family and support strata may overlap.

## Historical selectivity transfer

[Repeated fits](historical_seeds.tsv) report three matched seeds per model on existing historical receptor masks. The task presents a measured active and a measured weak target for the same molecule. It is a two-receptor choice, separate from full-catalogue retrieval. [Receptor priors](transport.tsv) and [controls](transport_controls.tsv) use stricter source-paper exclusions and no query chemistry in the prediction itself. On the family mask with both receptors withheld, there are 10,120 contrasts from 5,303 ligands. The 24-neighbour receptor prior reaches .64283 versus .5472 for random regions. Matching each random row's similarity distribution to the real geometry gives .5418. The paired increment of +.1011 has a scaffold interval [.0801, .1221] and remains at least +.0752 when deleting any one receptor. Six tested widths from 1 through 96 favour the aligned regions over this control. However the no-cavity baseline reaches .6298 at width 24 and .6867 at width 12. The protein mask scores below chance at width 24. This experiment separates receptor propensity from learning which ligand reverses a receptor preference.

## Reproduction

## Reproduce the tables

Set `RANKING22_OUTPUT` to the authorised ranking output folder containing the nine signed input summaries listed in [the export manifest](evidence.json). Run `python evidence_v2_22.py NEW_DIRECTORY` in the [export source directory](../../studies/ranking/). The export needs Python 3.11 and does not load measurement arrays. [The archive manifest](archived.json) records the older exporter and original ten table digests. Empty fields are written as `NA` for the public edition. Each table was reconstructed and all fields were checked against the original after this missing-value conversion.

The official historical and native model comparisons are separate from these forecast-level interventions. See the [historical reconstruction](../../../../docs/historical-acquisition.md).
