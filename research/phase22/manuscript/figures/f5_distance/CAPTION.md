# Held proteins, retrieval effort and ordering

**Suggested caption.** (A) Historical Komet made eight calls for the 155 BioSNAP held proteins least similar to training receptors. All eight were reports. The graph recovered 143 reports from 175 calls at its own validation cutoff. When each method was restricted to eight calls in this group, all recovered eight reports. (B) At an equal 175 calls, the graph and the reciprocal combination recovered 25 and 32 additional reports over Komet. Thick bars denote nominal paired 95% intervals over 4,096 crossed resamples of molecular connectivity and protein identity. Thin bars show a simultaneous sensitivity over 126 post hoc comparisons. They include zero at this budget. (C) At 1,629 calls across the full panel the graph recovered 50 more reports. The least similar group gained 75 reports, of which 65.5 were associated arithmetically with the increased number of calls. Across all groups, improved ordering contributed 52.5 reports and reallocation contributed −2.5. The observed gains reflect both ordering and threshold policy. These are exploratory development comparisons.

**Definitions.** The full panel contains 5,340 candidate pairs and 2,578 reports. Sampled nonreports have unknown biochemical activity. For a held protein, take the strongest similarity to any training receptor under the archived combination of normalised alignment, domain and sequence similarities. The lowest similarity group has 390 reports in 1,384 candidate pairs and covers 1,144 connectivity groups. B correction is `B_both_full`, graph is `graph_walk` and graph plus reciprocal is `dual_walk`. All methods use the same official roster and differ in training banks, features and fit budgets.

Cutoffs maximise validation Matthews correlation on the complete validation roster. The 8 and 175 local budgets are the observed low-group workloads at the Komet and graph cutoffs. The proportional allotment from 1,629 panel calls is 422. Scores tied across a cutoff receive proportional weight for fixed-budget comparisons. For panel C, hold the number of calls per group fixed at Komet’s allocation, then at the graph's allocation. Average the change from switching rankings under each. Reverse the roles to estimate the allocation term. These terms sum exactly before rounding. They are descriptive and do not assign causality.

**Alt text.** At an equal 175 calls for poorly represented receptors Komet recovered 118 reports, the earlier B correction and graph each recovered 143, and the graph with reciprocal evidence recovered 150. The nominal graph advantage remains positive when leaving out one low-similarity protein at a time. The overall gain at 1,629 calls comes from 75 and 38 additional reports in the first two similarity groups and 63 fewer in the strongest similarity group.

## Reproduce

Use Python 3.11 with NumPy 1.26.4 and Matplotlib 3.11.2. DejaVu Sans ships with Matplotlib. The 184 × 143 mm vector outputs use embedded fonts in PDF and glyph outlines in SVG. The published `distance` folder includes the companion inputs and independent numerical checks. Define `F5` as the path to `research/phase22/evidence/f5_receptor/komet` and use a fresh output directory `CHECK`. From this figure folder run

```sh
python "$F5/distance/check_distance22.py" "$F5/graphs/paths/public"
python extract_distance.py "$F5/distance" --out "$CHECK"
python draw_distance.py --out "$CHECK"
```

The extractor checks the parent manifest, all displayed totals and the accounting identities. The drawing reads its own checked `plot.json`. Compare regenerated outputs with `manifest.json`. Binary identity of vector files depends on Matplotlib and the rendering environment.
