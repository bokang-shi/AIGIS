# Independent ranking with a protected leading trio

## Decision

Keep the combination as an exploratory option. On Original development, agreement among receptor models followed by a neural estimate of reporting gives **.770772 MAP@10**. The evidence supports preserving the first three positions during the second operation. It does not establish a biological advantage for the tail model. Reassigning protein information in that model performs equally well. No production decisions changed.

| Comparison | MAP@10 | Active first | Weak first | Active at ten | Weak at ten |
|---|---:|---:|---:|---:|---:|
| Phase XIX registered dominance | .769205 | 13,375 | 1,466 | 19,564 | 7,879 |
| Registered initial neural policy | .769362 | 13,375 | 1,466 | 19,568 | 7,936 |
| Neural reporting policy on original leaders | .769480 | 13,375 | 1,466 | 19,568 | 7,891 |
| [Receptor agreement](GP_DEPLOYMENT.md) | .770478 | 13,428 | 1,464 | 19,564 | 7,879 |
| Agreement and reporting | .770772 | 13,428 | 1,464 | 19,568 | 7,891 |
| Agreement and reassigned neural reporting | .770775 | 13,428 | 1,464 | 19,573 | 7,890 |

All 21,856 molecules contribute to the counts. MAP uses the same 18,164 positive molecules as the original comparison. The 3,532 earlier molecules and one later veto retain incumbent orders. Grouped intervals are descriptive. Global calibration and ordering choices from Phases XV and XVI, including the Phase XVI local map, used original development outcomes. Current comparisons therefore cannot support a new validation claim.

## Evidence

The 52 fits comprise four excluded roles. Each supplies three seeds for each of three set-based architectures, plus four ablations. The score heads recover a contextual ordering, reporting, conditional response and a mixture. The raw fused ranking wins .02079 against its pointwise counterpart and .01743 against the purely listwise arm. It attains .70689 against .70791 after reassigning protein information. It should not replace the stronger incumbent. The registered transfer at .769362 changes MAP by .000157 [−.000720, .001034]. Its 49 newly admitted active observations cost 45 displaced actives and 57 extra weak returns.

A secondary policy from the same sealed forecast uses the reporting score, permits no changes at the first three positions and requires an incoming candidate with no worse predicted positive probability and conditional sign. This is an exploratory readout of one of 72 ordering options. Applied after the earlier receptor model it adds .000294 [.000079, .000508] relative to agreement alone. The matched reassignment differs from the biological version by only .000003. The incoming tail permits 13 active gains and nine active losses, plus 16 weak gains and four weak losses. It does not recover an active on the 143 previously unreachable queries. The leading change of 83 active gains and 30 losses comes entirely from the preceding receptor model.

Combined improvement against the starting order is .001567 [−.000960, .004093]. Removing group 10 leaves .000292. Removing the most favourable group from the reporting-only change leaves .000239. These cuts are sensitivity checks on a familiar panel. They do not correct for many attempted policies or confer external validity.

## Reproduction

Read the [fit plan](EXPERTS.md), [training code](expert_fit20.py), [role-specific placements](expert_read20.py), [counterfactual composition](compose_sets20.py) and [fresh composition adapter](combine_live20.py). The fit denominator, placebo, matched input and single-query guards are retained in the private receipts. The marker called `probability` in these files means the reporting head. A recorded weak result is an observation. An unreported result is not a measured weak result.

The private directory `workstation/admission/expert_A/trained` in Phase XX contains the 52 weights, portable service card `285d118fa44606be65c07ee1d0af4d215e0f3e247267d64b4250bdbeec8f72ed`, ensemble `6ba10b4f6e23ce44aad6a732262e1da018b2a3d1dba1a731b4dee16701e0aa5d` and rank assessment `3edcba105a638a5cc77c46b8469e00cdf48735c039e51f649980dfd36264a1dc`. The compound-specific forecast under `compose_set_A` was signed as `d0ef99ac321bb0b05def64c6a67aeb2d146a39350ad18be770d0f663a008a26c` and measured as `c9302b703a4dae33ecb3053122a6d73d101e0f06f10d32457c6842eddf24b948`. Use `corroborated__fused__probability` in `orders.npz`. Comparison `corroborated__decoy__probability` retains genuine first-stage agreement and scrambles only the second model.
