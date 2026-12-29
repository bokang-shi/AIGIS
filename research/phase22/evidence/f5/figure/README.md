# Screening yield and classification on held proteins

**Figure. Performance on the original BioSNAP unseen-protein development split.** The panel contains 5,340 pairs involving 436 held proteins, with 2,578 documented associations and 2,762 sampled non-reports. Each method ranks the same pairs. All summaries are exploratory. The non-report class contains no requirement for a measured inactivity result.

**A** fixes the number of follow-ups at 1,629, the number predicted positive by the three-start Komet model. The support average retrieves 1,594 reports and 35 sampled non-reports. Komet retrieves 1,540 and 89, respectively. In 8,192 paired product-bootstrap samples the additional yield is 54 reports, with a 95% percentile range of 7.4 to 134.5 at the nominal workload. The prior relation and ligand-edge mixtures already retrieve 1,590. The additional four over either mixture remain uncertain.

**B** compares average recall as the sampled-class selection rate varies from zero to 5%. Divide the empirical ROC integral over that interval by 0.05. Markers show percentage-point differences from Komet. Intervals show the 2.5th and 97.5th percentiles after recomputing the curves under 4,096 paired product resamples of molecule-connectivity and protein groups.

**C and D** compare each classifier after it chooses its own complete-block threshold maximising the Matthews correlation coefficient on the shared 2,768-pair validation set. Komet precision and recall are 94.54% and 59.74%. Values are percentage-point differences. Intervals are paired 95% normal approximations using the sum of the two cluster influence variances with the chosen cutoffs fixed. Different classifiers can select different numbers of pairs. The confidence intervals take no account of model search or refitting.

The support average combines three boosted objectives. The single omission control excludes the query’s protein group. All eligible uses only models that never saw the query protein during fitting or evidence extraction. Signed recovery consults two additional neighbourhood models. Eligibility varies from one bank for 2,767 validation rows to six for every scored pair. Matched banks A and B instead use six throughout after different outer protein omissions. Their smaller training references and shared fits make them correlated sensitivity controls. All four panels concern experimental pair classifiers, independent of the release’s target list and separate response model.

## Recreate the figure

The source `draw_f5.py` reads only `plot_data.tsv` and `sources.json`. It checks the aggregate file hash before plotting. Run `python draw_f5.py --out rendered --png` in a Python environment with Matplotlib. The reference uses Python 3.11 and Matplotlib 3.11.2. The output is a two-column 183 × 140 mm PDF and a matching SVG. The optional PNG is a convenience preview. The vectors use the DejaVu Sans typeface bundled with Matplotlib.
