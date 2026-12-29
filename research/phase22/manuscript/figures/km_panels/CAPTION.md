# Graph effects and absolute performance on two double-cold panels

**Suggested caption.** (A) The Phase XX neural reference outperformed the relative graph on both development panels. Adding one quarter of the graph score changed AUROC by −.001039 on BindingDB and −.000004 on BioSNAP. (B, C) Sensitivity to each intervention is the aligned score minus its matched control. The figure subtracts the BindingDB sensitivity from the BioSNAP sensitivity and multiplies by 100. Positive values denote greater sensitivity on BioSNAP. Aligning the relative graph instead of exchanging pairs increased within-protein concordance by .16800 on BioSNAP and .00612 on BindingDB, a difference of 16.19 percentage points [9.06, 23.32]. Each rectangle excludes both receiving drug and receptor clusters. Scores average 16 rectangles and then six allocations of the same records. Intervals show an approximate simultaneous 95% sensitivity over 50 exploratory contrasts using marginal cluster standard errors and a Bonferroni bound. The panels differ in outcomes and sampling. Recovering BioSNAP reports against sampled nonreports and distinguishing stronger from weaker measured BindingDB responses answer different questions.

## How to read each row

- A diamond in A marks the programme's neural comparator for that panel. The open circle adds 0.25 times the relative graph score on its original scale. The square marks the relative graph alone. Horizontal connectors show differences from the comparator. They are not intervals. The remaining rows show a supervised model whose graph omits class signs, a graph that exchanges endpoints within class, and a product model fitted only on endpoint-preserving contrasts.
- B compares compounds at fixed protein. C compares targets at fixed compound. Each mixed entity gets one vote per rectangle, except in the open-circle sensitivity, where every opposite-class pair gets one vote.
- Static and relative graph effects compare observed graph connectivity with exchanges preserving both endpoint degrees within each class. The relative kernel also standardises similarities against each query's reference bank. Pair weighting revisits the relative graph comparison only.
- Retain signs compares class-specific layers with a merged graph at the same occupied pairs. The sign stress test compares the aligned graph against the maximum feasible number of sign changes preserving endpoint totals and occupied pairs. Both receiving models still learn from real training labels.
- Product identity compares the aligned interaction model with reassignment of all historical protein representations. Catalogue compares the six catalogue views with the mean forecast across twelve reassignments matched on exposure and channel availability. With sequence repeats that comparison with the six sequence channels fixed. Catalogue channels include regional language representations. The two rows do not directly test their interaction.
- The widest interval family includes all ten specified interventions across three primary scores and two pair-weighted sensitivities. Model selection and training variation are outside the intervals. All outcomes in this figure had been examined previously. No independent evaluation is reported.

**Alt text.** AUROC fell from .71238 to .53172 on BindingDB and from .84698 to .80680 on BioSNAP when replacing the neural comparator with the relative graph. The additive correction was nearly neutral. The forest plots show a larger effect of swapping graph links for BioSNAP, particularly when comparing molecules at fixed receptor. Preserving the links but removing their signs gives smaller, less certain differences.

## Reproduction

Use Python 3.11 with NumPy 1.26.4 and Matplotlib 3.11.2. DejaVu Sans ships with Matplotlib. The saved PDF embeds the used glyphs and the SVG stores outlines. Both are 184 × 156 mm with vector marks. A full two-column width is recommended. No confidential datasets or third-party checkpoints are required.

From the directory containing this caption, set `ROOT` to the published `research/phase22/evidence/km_graph` folder and `CHECK` to a fresh proof directory. The default drawing reads the packaged, checksum-verified plot table. The independent audit reconstructs every plotted effect and bound from the original component studies.

```sh
python extract_panels.py "$ROOT/panels" --out "$CHECK"
python audit_panels.py "$ROOT" --figure "$CHECK"
python draw_panels.py --out "$CHECK"
python audit_panels.py "$ROOT"
```

Compare the regenerated files against `manifest.json`. Exact PDF and SVG byte reproduction depends on Matplotlib and the font environment. The table, source digests and arithmetic audit can run with the Python standard library alone.
