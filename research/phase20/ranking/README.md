# Can a model of the whole candidate set replace the existing order?

The original benchmark has 21,856 queries, of which 18,164 contribute to MAP@10. On 18,323 eligible later molecules we scored the full established protein axis with six neural designs. The remaining rows keep the Phase XIX predictions. Every score below includes the whole benchmark. These are development estimates with inherited calibration and outcome-guided model selection.

| Decision | MAP@10 | Active at ten | Weak at ten |
|---|---:|---:|---:|
| Phase XIX guarded order | 0.769205 | 19,564 | 7,879 |
| Combined order | 0.770772 | 19,568 | 7,891 |
| Adaptive admission used as the starting order | 0.771350 | 19,682 | 7,918 |
| Full replacement by the neural consensus | 0.688576 | 18,391 | 7,547 |
| One agreed replacement at ranks 7–10 | 0.771435 | 19,701 | 7,937 |

**Keep the existing leader.** The neural consensus adds 70 and displaces 51 measured active pairs in the restricted intervention. It also adds 107 and displaces 88 weak pairs. The paired MAP@10 change against adaptive admission is +0.000085 with a group interval of −0.000362 to +0.000532. This does not justify the added cost. Compare the [simpler related-protein intervention](../admission/ADMISSION_NUMBERS.md), which reached 0.771439 and returned fewer weak pairs. These are alternative interventions. Their effects cannot be summed.

## Design

1. [Build the candidate set](deck20.py) from the pinned admission release and role-excluded features. Hold out the destination role throughout training. The network never receives the query ID, target ID, original top ten or original order.
2. [Fit six designs](slate20.py) on each of four roles and three seeds. Compare local features, summary features pooled across all candidates, an approximate average-precision loss with measured sign discrimination, mapped neighbours, reassigned neighbours and neighbour geometry without those extra losses. The [fit ledger](evidence/fits.tsv) contains one digest per model and prediction file.
3. [Seal decisions before evaluation](tournament20.py). Average each design over seeds and use equal weights for the pooled, precision, mapped and geometry designs. The restricted rule requires agreement with the tree estimates and all four constituent designs on direct and reported evidence. A challenger can replace at most one protein. The first six remain unchanged.
4. Evaluate the [whole benchmark](evidence/whole.tsv), [eligible later cases](evidence/late.tsv) and [role-specific changes](evidence/splits.tsv) separately. Paired intervals describe sampling variability under this comparison. They do not correct for choosing among the 37 policies.

## Research replay

Use an isolated copy of the private study environment. Bind `XX` and `SCR` to the persistent and scratch roots with the earlier feature releases available. Preserve source bytes. The [runner](play20.py) expects an accelerator supporting bfloat16. Run `deck20.py` once, `play20.py study INDEX` with indices 1–12, then `tournament20.py 3`. The latter reads the scores, writes a decision digest and only then reads outcomes through the earlier assessment module. The [sealed record](evidence/sealed.json) and [checksums](evidence/signed.json) permit inspection without the molecular banks. Use separate output roots for any new fit. No implementation in this directory is selected by the public predictor.
