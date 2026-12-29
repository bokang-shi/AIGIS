# Biological evidence in Joint Prediction across three chemical graphs

29 December 2026 · Phase XXII · Original development cohort

**The effect of aligning biological information grew when other molecules could contribute predictions.** Independent Prediction gained .01138 MAP@10 [.00352, .01923] over matched reassignment. Joint Prediction on complete historical role libraries gained .01777 [.00809, .02745]. Subtracting these paired changes leaves an additional .00639 [.00236, .01043]. The result concerns one matched module. The best complete predictor and its settings remain unchanged.

## What changed

Each alternative uses the same cross-fitted WaveFit experiment. The two receptor kernels use .45 of the same assay-panel information and .55 of either correctly aligned biological similarity or its matched reassignment. Biological similarity combines sequence, language-model, family, molecular function and pathway evidence. We changed the alignment of the recipient's predictions and the peer predictions separately. A third comparison uses the assay panel alone. Neither observed library responses nor chemical group IDs enter the peer rule.

Every graph uses 12 other owners from the same library. Alias records cannot supply repeated votes. Historical edges follow the previously frozen library design. The hybrid graph combines fragment, scaffold, atomic environment, pharmacophore, torsion and atom-pair similarity. The interleaved graph takes peers from four separate rankings. The latter two graphs also use a chemical-support discount. Thus cross-graph variation tests the sensitivity of the result to the complete peer rule. It cannot be attributed to topology alone.

### Shared development subset

All comparisons below use the same 18,322 eligible later submissions to 2,117 targets. The two registered exclusions are retained. The 17,577 distinct owners are counted within roles. MAP and recall average the 14,631 queries with measured positives. AP@10 uses the full number of known positives in its denominator. Measured active and weak entries are counted across all 18,322 queries. Active–weak concordance uses 6,119 queries with both types, assigning ties to pairs omitted from both lists.

The nominal 95% intervals use paired query differences with chemical groups as clusters. There are 1,050 groups contributing to MAP. Library membership can induce dependence across those groups. The accompanying tables include an alternative interval clustering on the whole library. For complete roles this produces only four units, so interpret it as a sensitivity check. Repeated partitions, models and comparisons use the same underlying cases. Intervals do not adjust for selection or model refitting.

## Historical graph

| Assignment | Libraries | Queries per library | Distinct owners per library | Reassigned MAP | Aligned MAP | Paired gain [95% interval] | Align peers alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whole role | 4 | 4,579–4,582 | 4,321–4,432 | .64410 | .66187 | .01777 [.00809, .02745] | .01488 |
| Hash near 512 | 36 | 501–518 | 480–493 | .63544 | .65382 | .01838 [.00690, .02985] | .01393 |
| Hash near 96 | 186 | 93–105 | 93–96 | .62217 | .63703 | .01486 [.00501, .02471] | .00515 |
| Chemically close | 186 | 94–138 | 93–96 | .63468 | .65075 | .01607 [.00620, .02594] | .01282 |
| Chemically dispersed | 186 | 94–106 | 93–96 | .62015 | .63582 | .01567 [.00615, .02520] | .00537 |

On whole roles, aligning only peers adds .01488 [.00757, .02219]. Aligning only the recipient adds .00545 [.00268, .00822]. When the recipient is already aligned, aligning peers adds .01232 [.00446, .02017]. The interaction is −.00256 [−.00501, −.00012], consistent with partially overlapping evidence. Hit@1 improves from .60023 to .61404, Recall@10 from .75846 to .78891, and active–weak concordance from .74826 to .78513.

**All 15 combinations of graph and library design have positive lower chemical-group bounds for both-side alignment and peer-only alignment.** The added alignment advantage over Independent Prediction has a positive lower bound for all three graphs on complete roles, hash groups near 512 and chemically close groups. Its interval crosses zero on all three graphs for small hash and dispersed groups. Stronger peer effects in coherent libraries are a useful hypothesis for future testing.

## Which entries moved

Each count below represents a measured query–target association entering or leaving the specified cutoff. Reordering within the cutoff counts as neither. Unmeasured pairs have no active or weak label.

| Whole historical roles | Added | Removed | Net |
|---|---:|---:|---:|
| Active at 1 | 414 | 212 | +202 |
| Weak at 1 | 100 | 146 | −46 |
| Active at 10 | 637 | 107 | +530 |
| Weak at 10 | 627 | 214 | +413 |

![Change in the fraction of measured active and weak associations returned at ten by support](support.svg)

The extra weak entries are concentrated in heavily supported targets. The archived 501+ support category contributes +337 active and +358 weak entries at ten. The 6–25 category contributes +95 active and −3 weak entries. The 501+ changes correspond to +2.93 percentage points [.05, 5.81] among 11,502 actives and +4.15 [.60, 7.69] among 8,632 measured weak pairs. Across all support levels the corresponding changes are +2.92 [.78, 5.07] for active and +3.15 [.67, 5.63] for weak. A targeted tail correction deserves evaluation.

**The apparent 6–25 gain is highly concentrated.** Its +7.87 percentage points [−3.75, 19.49] across 1,207 actives include 94 gains on MLKL, 90 from one chemical group. Only two targets and three groups supplied any gains in this stratum. Similarly, SCN8A accounts for 63 gains in 26–100. Among 501+ targets, PDGFRB contributes 208 added and 5 removed active entries. KDR contributes 139 added and 8 removed weak entries. These target examples were chosen after observing the results. MLKL and SCN8A each have only two groups contributing measured active pairs, so the target table leaves their uncertainty limits blank.

Association intervals use one row per measured query–target pair within each support stratum, clustered on the query's original chemical group. The library sensitivity uses the same rows clustered on library ID. Intervals are suppressed for fewer than three contributing groups or fewer than two membership changes. The overall recovery effect on measured active associations remains positive at +1.19 percentage points after excluding the three most favourable chemical groups for this contrast.

Omitting chemical groups 2, 7 and 27 leaves a paired gain of .01799 [.00804, .02795] across 14,163 positive queries. The lowest archived similarity stratum, below .4, gains .02668 [.00258, .05079] across 3,138 positives. The stratum at or above .6 gains .01170 [.00415, .01925] across 4,695. These exploratory differences do not establish an interaction with novelty.

## Tables and verification

[Overview](overview.tsv) · [All contrasts](contrasts.tsv) · [Absolute scores](predictions.tsv) · [Library ranges](sizes.tsv) · [Library counts](allocation.tsv) · [Support counts](support.tsv) · [Paired association rates](associations.tsv) · [Targets with at least ten entries gained or lost](target_examples.tsv) · [Subgroups](subsets.tsv) · [Evidence manifest](evidence.json)

The contrast file reports the test and reference kernels. `union` and `null_union` denote the aligned and reassigned combined kernels. `biology` and `matched` give their biological-only analogues. `panel` provides the common assay component. The suffix `only` changes one participant while holding the other at the reference. The suffix `given` holds the other at the test setting. Independent contrasts repeat across partitions to retain the relevant clustered uncertainty. Only the paired change has meaning in the interaction and beyond-independent rows, so those rows omit absolute scores and entry counts.

Run `evidence_v5_22.py` in the private research workspace to verify both original issuance manifests, all three sets of orders and all 20 library assignment packets, then regenerate the nine aggregate tables and the figure. No weights, per-query outcomes, molecular identities or credentials are included.
