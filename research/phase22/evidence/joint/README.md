# What survives Joint Prediction?

This study uses the later development set, four roles, 18,323 queries and 2,117 eligible targets. Each role is omitted when fitting its own learned models. The value of Joint Prediction depends on the supplied library. The whole-role condition is called `official` in the files. It contains many more peers than the small-library conditions. Scores here must stay separate from the original fixed benchmark and the reviewed-proteome experiment.

## Active recovery and weak exposure

MAP@10 uses the full measured active count for each of 14,631 positive queries. Hit@1 and recall use that population too. Top-ten counts sum measured interactions across all 18,323 queries. Every output has ten distinct targets. Unmeasured cells are unknown. Pair preference concerns 6,119 queries with both kinds of measurement. A model can improve MAP and increase weak exposure simultaneously.

| Whole-role condition | MAP@10 | Hit@1 | Recall@10 | Active at ten | Weak at ten |
|---|---:|---:|---:|---:|---:|
| Retained Independent | .671951 | .622514 | .796396 | 14,199 | 6,687 |
| Response-informed Independent, signal | .675034 | .628528 | .796601 | 14,212 | 6,655 |
| Ordinary Joint, retained input | .710858 | .666462 | .825778 | 14,687 | 7,109 |
| Response ensemble with conflict penalty | .716930 | .673843 | .828067 | 14,740 | 7,128 |
| Above with target specificity | .717560 | .673638 | .828210 | 14,742 | 7,053 |
| Response signal with geometric agreement | .714568 | .670563 | .829376 | 14,764 | 7,011 |

[All scores](confidence/metrics.tsv) and [paired comparisons](confidence/response_contrasts.tsv) show a +.006701 difference in MAP for specificity versus ordinary Joint, with a nominal group interval of +.002336 to +.011067. The full change combines different molecular scores, edges and exchange. The [increment from specificity alone](contrasts/effects.tsv) is +.000630, with an interval of −.001286 to +.002546. Specificity raises a peer target when nearby opinions exceed its average support among other structures supplied to the same library. This removes 75 measured weak entries versus the response ensemble while adding two measured actives.

In the first three layouts of up to 96 structures, geometric agreement on the response signal improves MAP on ordinary Joint by .006535, .006733 and .006684. It also exposes 42, 106 and 37 fewer weak interactions, respectively. These are alternative partitions of the same queries. The initial screen tested 187 methods across five layouts. Intervals computed after selection are descriptive and have no multiplicity adjustment.

## Biological alignment

The [crossed experiment](../../studies/joint/CONTACT_STUDY.md) changes the mapping of the protein relationships in both molecular model fitting and edge training, and crosses the recipient, speakers and edge assignment. The panel experiment changes the assay relationship mapping. These are matched interventions on defined inputs. They do not remove every historical protein-dependent signal from the system.

- [Independent alignment](effects.tsv) helps by .004373 MAP, with a nominal interval from .000963 to .007783. The comparison is .668000 aligned versus .663628 reassigned. Direct input alone scores .662520.
- Under whole-role voting, aligned .707565 versus reassigned .708017 gives −.000452, with an interval from −.004595 to .003690. There is no convincing whole-library gain. The assay-panel contrast is +.001619 and uncertain.
- A rule mixing one and two steps of voting with geometric agreement restores a positive [alignment difference](contrasts/effects.tsv) in each initial small layout. Hash mixing gives .003834, nearest-seed grouping .003992 and spreading .003275. The same rule on the whole role gives +.001632 with an interval spanning zero. The [composition plan](../../studies/joint/REPRESENTATIVE.md) fixes the next test before changing allocations.

## How to audit the numbers

Start with [molecule and peer scores](metrics.tsv), [control checks](controls.tsv), [subgroups](subgroups.tsv) and the [edge and operator interactions](contrasts/interaction.tsv). The [response screen](../response_voting/metrics.tsv) precedes the specificity study. The [tree screen](nReadTree/metrics.tsv) and [set models](nReadNet/metrics.tsv) are upstream candidate-level experiments. Keep their `late` and `pooled` populations separate. [Historical feature differences](nAuditH/differences.tsv) are a technical audit. Receipts retain the source table digests and any export changes. The large response comparison table is an excerpt, selected by method, reference and layout, without using the direction of an effect.

The scripts and [execution manifest](../../studies/joint/recipes.json) describe private development runs. No configuration on this page changes the released default, and no independent reserved evaluation enters these tables.

The [24 additional layouts](repeated/README.md) include the planned alignment contrast and repeated response-aware comparisons.
