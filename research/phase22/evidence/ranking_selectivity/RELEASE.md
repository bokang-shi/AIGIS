# Measured selectivity beyond the candidate panel

29 December 2026 · Phase XXII · Original development data · Experimental models

**Protein information helped distinguish active from weak targets in several chemically distant series.** In the distant subset, the aligned model scored 85.75% concordance versus 62.41% with protein inputs removed. Three large series drove the difference. Keeping the same receptor pair fixed across molecules revealed a separate weakness in predicting reversals of selectivity.

## What was measured

All 18,323 eligible later queries competed against 2,117 receptors. The existing identity veto was unchanged. A separate evaluation extracted the 31,224 unique measured interactions from 18,049 of these molecules. The scorers received sorted molecule and receptor indices without polarity. There were 18,125 active and 13,099 weak measurements. Every molecule with both outcomes contributes the fraction of its active–weak comparisons assigned to the correct order. A tie receives half credit. Each molecule then has equal weight.

| Opportunity | Molecules | Pairs | Groups | Aligned | Protein inputs removed | Prior strict specialist | Aligned minus removed, nominal 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| All opposed measurements | 6,119 | 10,753 | 246 | .83319 | .75100 | .81627 | +.08219 [−.01341, +.17778] |
| Similarity below .40 | 1,667 | 2,857 | 70 | .85747 | .62410 | .77738 | +.23337 [+.01638, +.45035] |
| Below .40, omitting groups with active P10721 | 1,584 | 2,613 | 69 | .88230 | .64154 | .77750 | +.24075 [+.01485, +.46666] |
| Both targets in the original probe lists | 4,719 | 6,853 | 190 | .84768 | .79652 | .85310 | +.05115 [−.02198, +.12428] |
| At least one target outside the lists | 1,980 | 3,900 | 118 | .78116 | .57886 | .69634 | +.20231 [−.02314, +.42775] |
| Only weak target outside | 1,384 | 2,448 | 84 | .90173 | .61135 | .73063 | +.29038 [+.03366, +.54709] |
| Only active target outside | 307 | 460 | 36 | .31479 | .30637 | .60084 | +.00843 [−.11162, +.12847] |

The original probes combine five existing ten-target lists, with duplicate receptors counted once. Pair strata can include the same molecule. Panel membership and true polarity define retrospective diagnostics. Neither is an actionable prediction of which omitted target will be active. These results concern ranking among observed assay outcomes. They carry no replacement claim for the complete AIGIS retrieval pipeline.

## What changed in training

The two new graph models use identical molecular graphs, pharmacophore descriptors, learned receptor identities, training records, losses, seed and 19 epochs. Their measured-response head is distinct from the heads for report frequency, activity, quantitative potency and unsigned exposure. The aligned model adds protein metadata, sequence representation, domain residuals and residue-region context. The matched control suppresses all four protein feature blocks in that model. Both models retain receptor identities and pharmacological supervision. The comparison estimates the protein contribution within this model family.

The prior strict specialist is a previously trained pair network using five fingerprint views and its own receptor encoder. Comparisons against it involve different training resources. On all measured interactions, pooled active-versus-weak AUROC was .78869 aligned, .78128 with protein inputs removed and .80850 after averaging the aligned and strict specialist sign logits. Across the 408 receptors with both responses, the respective equal-receptor AUROCs were .6794, .6805 and .6424.

## Scope of the effect

The distant estimate falls to +.04961 if chemical groups receive equal weight. Removing the largest positive group leaves +.13245. Removing the largest three leaves −.02416 [−.07387, +.02555] across 951 molecules. The three largest groups feature Q8NB16 against Q13546, P09619 against P35968 and P49840 against P49841. Another group involving P09619 and P35968 went in the opposite direction. In four held development roles the all-assay differences were −.01958, +.14326, +.08076 and +.13139.

For 120 unordered receptor pairs the development measurements contained both directions of selectivity. On each pair, compare two different molecules, each measured active at a different member and weak at the other. The mean AUROC over these pairs was .6589 aligned, .6899 with protein inputs removed and .5995 for the prior strict specialist. The 132,911 comparisons share molecules. This is a demanding test of molecule-specific direction after fixing receptor identity.

Intervals use a paired sandwich estimate clustered by the original chemical group and a t reference. They condition on the fitted policies and exploratory subgroup selection. They exclude variation across training seeds and do not adjust for multiple searches. The largest gains support further investigation of those series. They give limited evidence of broad superiority.

## Source and time controls

A second identity audit covered 934,782 fitted chemical components and 185,143 additional contributing structures. It screened all 21,856 original development queries using original exclusions, chemical connectivity, canonical and neutral structures, fingerprint variants and transitive components. No fitted component linked to a query. No active or weak query label was attached to an overlapping component under these tests. Related analogues can remain.

The expanded bank contains 440,759 distinct dated C/P donors, 494,023 additional representatives and 1,913,005 consolidated associations, including 59,523 unsigned reports. C/P contributes 690,642 selected observations from 1976–2023, including 536,198 quantitative records. Supplementary W evidence uses its own activity rule. Its dates refer to compound records. Among 1,193,108 contributing raw links, 438,735 lack those dates. B contributes exposure only and 79,077 of its 295,898 raw links have unknown document dates. Raw link counts and final consolidated observations differ.

A sensitivity fit retained 787,533 donors with all constituent dates documented. It achieved .78865 overall, .73041 on distant molecules and .7183 on the receptor-pair reversal measure. The change affects training size and composition simultaneously. The broad bank and this sensitivity fit are retrospective. W compound dates cannot establish an assay cutoff.

## Additional controls

The contact study uses frozen cross-attention networks on the same earlier 50-position probe panel. Across two seeds the measured sign results were .82294 versus .78422 and .81286 versus .76211 with aligned versus suppressed biological inputs. The geometry study uses 18,292 later queries with two valid conformers, including 14,601 with active targets. Combined conformer, moment and topology features changed mixed-head MAP@10 from .54459 to .53959, with 161 more actives and 79 fewer weak returns at ten. Permuting those descriptors among molecules gave .53916. The evidence for a general geometric gain is weak.

## Reading the files

- `selectivity.tsv` and `controls.tsv` report concordance. The first comparison in each row is the aligned `common` sign score minus the named method. The `mean` column gives the named method. Numbers in `up` and `down` count groups.
- `groups.tsv` lists the 35 largest absolute chemical-group contributions. Weight is a sum of paired molecule effects, receiver is median chemical similarity, and the example pair carries the largest absolute contribution within the group.
- `discrimination.tsv` reports all-interaction and equal-receptor AUROC. `reversal.tsv` reports specificity reversals using a canonical target order and both equal-pair and comparison weighting.
- `probe.tsv` records the frozen 50-slot tests. Each delta is reference minus named method. The mixed-precision accelerator forecasts and full-assay CPU replay differ slightly. The geometry arm without a sign loss has no trained sign readout.
- `geometry.tsv` records the five retrieval heads with changes computed as combined geometry minus the named model.
- `calendar.tsv`, `identity.tsv`, `models.tsv` and `evidence.json` preserve counts, conditions and checksums. The final three graph forecasts were replayed on CPU in float32. Mean absolute logit differences versus the original 2,345,344 query–slot comparisons were .0202–.0206 across heads.
- `chemical` denotes removed protein feature blocks, `documented` denotes the date sensitivity, `pair_strict` denotes the original strict specialist, `dual` averages its sign logit with `common`, and `average` combines `common` equally with the four-specialist mean. `probe` in the all-assay table uses the same fixed panel on the CPU replay.

These are development-only experimental results. Production settings and reserved evaluations remain unchanged.

[Source, operating conditions and offline verifier](../../studies/ranking/study_v7/README.md)
