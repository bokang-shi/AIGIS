# What carries the held-protein signal?

**F5 BioSNAP development comparison.** The 5,340 supplied candidate pairs contain 2,578 reports and 2,762 sampled nonreports across 436 proteins and 2,882 molecular connectivities. A sampled nonreport does not identify biochemical inactivity. The horizontal coordinate is a difference from the indicated comparator. A positive value favours the named model or the unperturbed graph. The comparison uses previously examined development records. No independent assessment enters the figure.

**A. Validation thresholds.** Each model chooses the highest complete-tie threshold maximizing Matthews correlation on the same 2,768 validation pairs. Historical Komet issued 1,629 calls and recovered 1,540 reports. Graph plus walks (`graph_walk`) recovered 1,848 in 1,956 calls. Adding the reciprocal model (`dual_walk`) recovered 1,977 in 2,131 calls. Relative to Komet the gains in recall were 11.95 and 16.95 percentage points, with precision differences of −0.06 and −1.76 points. The thick paired intervals hold the validation thresholds fixed. The thin intervals re-estimate thresholds within each draw. Training rosters are shared while feature resources, size of effective reference banks and computation differ. Neither method uses Komet predictions.

**B. Equal numbers of calls.** Each model instead ranks all 5,340 candidates and issues the indicated number of calls, weighting ties at a boundary proportionally. Historical Komet recovered 1,540, 1,684 and 1,934 reports respectively. The thick lines show nominal paired intervals. The thin lines at 1,629 cover the search across 73 distinct alternatives for this endpoint. The 50- and 43-report advantages at this workload have simultaneous intervals of [−43, 143] and [−62, 148]. These are retrospective workloads. Search-aware bands are unavailable for the other two budgets.

**C. Collision-free swaps.** Compare the true graph with the mean forecast of three refits after swapping endpoints within label layers. Swaps preserve the degree of every raw molecule and receptor in each layer, freeze repeated connectivity–receptor keys and reject new collisions in either layer. The upper rows replace direct links (`graph_one`), direct links across both training-reference scopes (`graph`), or the walk representation (`walk`). The two scopes are the full allowed reference and a subset excluding the query connectivity. Swapping preserves full-reference degree. The degrees in the smaller subset can change, so its expected mass is recalculated. In the two lower rows, direct support and one-step fields remain intact. Only the longer paths change, with and without an added reciprocal model. Signals for direct pairing are substantially larger than the extra contribution of the long paths once direct evidence is available. AUROC differences are multiplied by 100. The simultaneous bands cover 23 within-study contrasts. Narrow intervals in C and D are printed beside their markers.

**D. Additional omission of matching chemical connectivities.** A strict graph model removes the relevant receiver and donor molecular groups in addition to receptor exclusions, retaining the same 5,340 queries. It scores .86694 AUROC. The comparator in the first row is a size-matched reference that allows molecular overlap. All remaining comparators use the same strict omissions. They reassign endpoints, retain marginal evidence only or remove one outcome layer. This reassignment permits multiplicity, unlike panel C. The strict advantage over reassignment is .09766 AUROC, compared with a loss of .03876 relative to the warm control. Removing molecule identity does not guarantee scaffold exclusion. AUROC differences are multiplied by 100. Simultaneous bands cover 37 contrasts.

Every interval uses 4,096 paired resamples. In each draw, molecular-connectivity and protein multiplicities are independently resampled and multiplied. The same weights apply to both sides of each comparison. The simultaneous families concern the indicated metric and study. They do not account for other historical model choices or the decision to examine these development data.

## Reproduction

Use Python 3.11 and Matplotlib 3.11.2 with its bundled DejaVu Sans. `plot.tsv` contains all 20 effects and all 26 intervals. `sources.json` records the exact input digests. `audit_graph.py` recomputes the effects from independent summary tables, checks class and call arithmetic, compares the two threshold policies, and reconstructs all 12 simultaneous intervals from the archived spreads and critical values. It imports neither plotting nor extraction code.

Set `EVIDENCE` to the public `research/phase22/evidence/f5_receptor/komet/graphs` directory and `CHECK` to a fresh writable directory. Run from the figure folder.

```sh
python -B extract_graph.py "$EVIDENCE" --out "$CHECK"
cmp plot.tsv "$CHECK/plot.tsv"
cmp sources.json "$CHECK/sources.json"
python -B audit_graph.py "$EVIDENCE"
python -B draw_graph.py --out "$CHECK" --png
```

The PDF and SVG are vector originals intended for a 184 mm two-column width. The PDF uses embedded TrueType fonts and the SVG uses outlines. Graphics packages and font versions can change the rendered bytes. The supplied manifest records the archival files.
