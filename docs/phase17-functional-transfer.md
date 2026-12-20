# Transfer to a protein without a donor family

This optional research component adjusts the order of recipients that have no measurements and no Pfam overlap with a measured donor. It keeps all supported and linked positions fixed. It learns how well each annotation view predicts a useful ligand neighbourhood. All coefficients are shared. Adding a protein requires a sequence and aligned annotation vectors, with no pharmacology labels or retraining on that protein.

## Inputs

Prepare the historical donor embeddings and both readout channels from the support model. Use one donor order throughout. For a recipient batch, supply a dictionary of recipient-by-donor similarity matrices named by VIEWS in functional_alignment.py. Missing annotations have zero overlaps.

- seq and esm encode weighted sequence overlap and centred sequence embedding similarity. mf, family, pathway and physical are the original functional, family, pathway and physical views.
- function, process and location use non-negated GO terms. Propagate up is-a links with a factor of .8 per step. raw_function, raw_process and raw_location only use the direct terms. path uses lowest-level pathway assignments.
- curated and contact combine experimental and database support by one minus the product of the two missing fractions in the functional and physical graphs. expression is co-expression. Keep edges above .1 and ignore text-derived support. The corresponding "_near" views compare shared contacts on historical donor columns only.
- functional_links.py supplies sparse ontology propagation and donor-frequency-weighted cosine similarity. Define the feature dictionary on the historical bank. New rows never change a previous score.

## Fit on training episodes

1. Form connected components by shared domain, duplicate sequence and strong sequence similarity. Mask whole components as pseudo-recipients. Exclude every study that measured any of them. Exclude test molecules matching a historical alias, fingerprint or nonempty scaffold. Rebuild both chemistry moments and donor summaries from the remaining bank in each episode.
2. Use prototypes to form donor centroids in the unit graph and language representation. Each observed active receives weight 1 and each measured weak record .5 before weighting by study size and ligand breadth. Leave unknown pairs absent.
3. Use matrices to construct 35 link features and 80 receptor summaries. For the strongest links in each view, the link features also compare that donor's chemistry with the remainder of the neighbourhood. The donor being scored is removed from its own neighbourhood centroid.
4. Use alignment_target with a reference sample of historical molecules. For each active observation, its pseudo-recipient membership weight is its paper-by-receptor active row count raised to −.35. Regress those standardized ligand alignments on the link features with regression. Weight each donor edge by the square root of its recipient's active row count capped at 13. Omit pseudo-recipients with zero active observations from this fit. Separately regress log(1 + active row count) on the receptor summaries using every training pseudo-recipient, ridge penalty .2 and scale floor .01.
5. Use a fixed unlabelled receptor reference to align the inferred exposure-head scale with that of the original field and to standardise the prior, using ReferenceScale.fit. Save these values, the coefficients and the feature order once. No query batch calibration is required.

## Score a recipient batch

The following uses caller-supplied inputs. Both molecular query matrices have one row per ligand. The prior is an estimate of how often an active record is likely to appear in the training domain. It is separate from the conditional pharmacological response.

```python
from aigis.phase17.protein.functional_alignment import matrices, projection, strongest

edge, summary = matrices(views, centroids, measured_count, active_count)
w = projection(edge, link_coefficients, temperature=.5)
prior = summary @ prior_coefficients + intercept
exposure, shift = scale.compile(w @ donor_exposure, prior)
response = .75 * (strongest(w, width=42) @ donor_response)
ranking = local_scores + shift + exposure_query @ exposure.T + response_query @ response.T
```

When local_scores include a nearest-evidence correction, keep it identical across models. Score every unlinked recipient before selecting the next ten for its assigned positions. The separate conditional_vote operation supports a smooth query-dependent donor weighting for comparisons. Its default temperature is an experimental option. The linear readout above uses the untempered weighted mean.

## Optional learned residual

functional_attention.py supplies a PyTorch version with three attention channels and a separate marginal exposure estimate. propose selects up to 52 donors from historical statistics. Concatenate the three returned tensors with the 80 receptor metadata fields, standardized using episode training rows and clipped to ±4. Train CrossField.predict and objective on one masked component split at a time. Weight each observed row by 1 for active or .25 for measured weak, inverse square root of the ligand's observation count and the paper-by-endpoint-by-receptor count raised to −.2. The separate marginal loss has weight .15.

The experimental comparison used 340 AdamW updates, batch size 192, one cycle with peak learning rate .0045, warmup fraction .18, weight decay .12 and gradient norm cap 2. Average independently fitted heads over three seeds. For scoring, use eval() and coefficients with the reference norm ratio for each model. Add .3 times the sum of its ligand-centroid score, molecular exposure score and offset. All training and calibration resources must be provided separately.
