# Figure • Held-protein ranking loses information when close training receptors disappear

**A.** A fixed eligible development pool of 19,375 BioSNAP pairs supplies five equal protein omissions in each of three assignments. Each fit uses 15,500 pairs. The random assignments match training exposure. The together and apart versions swap equal-degree receptors to concentrate or disperse their nearest neighbours. At prediction they omit the largest or smallest share of each receiver’s support respectively. Open symbols show the mean of the three assignment-specific AUROCs. Filled symbols show AUROC after averaging the three margin vectors.

**B.** AUROC changes compare apart with together in the 5,340 previously reviewed pairs and by strongest affinity to a training receptor. Receptor affinity combines alignment, domains and sequence. These strata contain 1,384, 1,598 and 2,358 pairs. Intervals use paired influence contributions grouped by molecular connectivity and protein, conditional on the fitted scores. The high-minus-low difference of differences is +.06677 [.02172, .11181].

**C.** Hold each family of five trained folds fixed. For a query protein, order the folds by how much of the weighted top-eight receptor neighbourhood remains available. Estimate scores at each position, averaging three repetitions as in A. Every receptor in this panel is legally absent from all folds. The original calibration panel cannot support this analysis, since most of its proteins appear in training. The x-axis ranks the available support. Its spacing carries no quantitative dose interpretation.

**D.** Points show the difference in within-protein concordance between the most and least supported choices. Each of 422 proteins with both reports and sampled non-reports has equal weight. Reassign each receptor’s pair of choices among receptors with comparable affinity and sample count. Grey segments show the central 95% of 4,096 such permutations. Vertical marks give the exact permutation expectation. These segments describe a null comparison, distinct from the paired sampling intervals in B.

The 436 proteins absent from training contribute 2,578 reports and 2,762 sampled non-reports. No measured-inactivity inference is intended. The fixed-inventory controls reuse 270 fitted models. The study is exploratory and changes neither the production predictor nor the formal independent evaluations.

## Reproduction

The 183 × 138 mm vector PDF and SVG use Matplotlib's bundled DejaVu Sans font. The source validates `aggregates.tsv` against `sources.json` and requires no raw records. Run `python draw_receptors.py --out rendered --png` for both vectors and a PNG review copy. The reference render used Python 3.11 and Matplotlib 3.11.2.
