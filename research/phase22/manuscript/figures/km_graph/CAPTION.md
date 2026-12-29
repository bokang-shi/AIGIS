# Historical graph structure and double-cold prediction

**Figure. Transfer of historical support and interaction information to unseen compounds and proteins.** Six development allocations each contain 16 rectangles. Each fit excludes the receiving chemical and protein groups and checks the identities of both endpoints. BindingDB compares 5,640 positive and 9,288 weaker measured interactions. BioSNAP compares 5,001 reports and 4,765 sampled nonreports. The latter are unconfirmed alternatives. Neither cohort supplies a new independent test.

**A. Predictive baselines.** Each dot is mean AUROC over rectangles. History sum adds chemical and protein effects learnt from eligible historical exposure and response summaries. The support-only model keeps which pairs occur in the historical graph while hiding their classes during graph feature construction. Both graph models learn from actual calibration outcomes. The anchor is the earlier Phase XX reference for that cohort. The projection reconstructs the anchor from one effect per compound and protein using that rectangle's occupied addresses and issued scores. This retrospective diagnostic cannot be applied to a single new pair on its own. A score dominated by additive variation can still require rich features to predict each effect.

**B. Training interventions.** Each point compares the same aligned relative graph with a refitted control. Rewiring changes which pairs occur while preserving both endpoint degrees in each class. Shuffled signs and hidden signs retain the original addresses. The two final alternatives preserve every ligand and receptor positive count at those same addresses. “Both degrees” averages three solutions from different random linear costs. “Max. change” moves the greatest feasible number of signs simultaneously. The first combines more fits than the unaltered model. The maximum-change comparison has equal starts. A change of +1 unit on the horizontal scale is +0.01 AUROC.

**C. Dependence on the baseline.** The interaction sketch fits three sets of 512 random products of molecular and protein projections after removing unrestricted additive effects from training labels and features. The first contrast compares landmark plus sketch against the same landmark plus a training-label-permuted sketch. The second compares the same model against the additive landmark predictor. The last adds one quarter of the sketch score to the neural anchor and compares with the unmodified anchor. Intervals in B and C use the paired chemical and protein cluster influence calculation, with shared underlying records across repeated allocations. They are nominal and exclude model selection uncertainty.

**D. Identifiability of pair specificity.** On each directed alternating cycle, the observed class assignment competes against its reversal. The two configurations contain identical counts for every compound and target. A sum of arbitrary molecular and protein terms scores a tie. Count positive contrasts as one and ties as one half. Average repeated discoveries of the same edge set before calculating concordance. Among the 4,761 distinct BindingDB cycles, 649 use exactly four rows. The final two rows use those 649 shortest cycles. Each of 859 distinct edges receives equal weight split among its cycles in the third row. The fourth averages 128 greedy, disjoint-group subsets, each containing 31 to 35 cycles. These are overlapping sensitivity checks. The control is the median across 24 exact-count historical refits. Its distribution is descriptive. The sketch's 84.18% overall drops to 48.77% after equal edge weighting on four-edge motifs and 44.96% with disjoint chemical and receptor groups.

## Reproduction

Use Python 3.11 and Matplotlib 3.11.2 with its bundled DejaVu Sans. The figure uses embedded TrueType outlines in PDF and paths in SVG. It contains no individual assay or molecule data. `plot.tsv` contains the numerical source for each plotted marker. `sources.json` identifies the 15 aggregate inputs and their SHA-256 digests. `manifest.json` covers the source, caption, data and exported vector files.

Supply the archived `research/phase22/evidence/km_graph` directory as `EVIDENCE`, and a new writable directory as `CHECK`. Run from the figure folder.

```sh
python -B extract_transfer.py "$EVIDENCE" --out "$CHECK"
cmp plot.tsv "$CHECK/plot.tsv"
cmp sources.json "$CHECK/sources.json"
python -B draw_transfer.py --out "$CHECK" --png
```

The renderer always validates the checked-in plot table before drawing. File hashes of rendered vectors can vary with the graphics library and font versions. The archival identity is given by the supplied manifest. The four panels are intended for a two-column figure at 184 mm width.
