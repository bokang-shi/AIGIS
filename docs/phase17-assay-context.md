# Historical assay context for an unmeasured protein

These research components estimate how a ligand differs from previously measured ligands in related publications. Each donor needs its historical observation and response representations. A recipient needs a nonnegative donor probability distribution constructed without its assay history. Use the positive, renormalised strongest 42 donor weights from functional_alignment. No fitting parameter is indexed by recipient protein.

## Local directions

Use one row for each publication, molecule, donor target and endpoint. Resolve duplicates upstream. Keep affinity and inhibition in separate endpoint columns coded 0 and 1. Retain active versus weak labels, with pX of at least 6 defining active for exact concentrations. A censored value may supply a binary label if known, but use NaN for its quantitative field.

The molecular representation concatenates three unit vectors using coefficients sqrt(.5), .5 and .5. The three views are the projected graph/text vector and the trained observation and conditional-response vectors. Apply identical transforms to historical and query molecules.

```python
from aigis.phase17.protein.assay_context import AssayBank, mixture

historical = mixture(graph_text, exposure, response)
bank = AssayBank(historical, ligand_index, donor_index, document_id, endpoint, active, px)
query = mixture(query_graph_text, query_exposure, query_response)
local = bank.project(query, donor_weights)
```

For each publication, donor and endpoint, the algorithm centres the binary response and the clipped quantitative outcome separately. It sums the molecular vectors weighted by the centred values. The direction is a unit vector attenuated by the square root of V/(V+1.5), where V is the sum of squared centred outcomes. Constant or unavailable outcomes give zero. Subtract the projection of the unit publication centroid before pooling. Each cell has square-root count weight capped at 8 and normalised within its donor. Its query weight is further multiplied by exp(10 times the similarity to that centroid). At donor level the square root of local mass adjusts the original donor weights. A fixed variant omits query weighting. The shuffle control independently permutes labels within each cell and preserves missing quantitative values.

## Shared coefficient model

In order, provide the five fields named in assay_objective.STATIC and then the projected local fields in their returned order. The five inputs are the shared exposure and conditional field scores, aligned donor exposure and conditional scores, and the receptor offset. Build all training rows from folds excluding the recipient family, corresponding papers, aliases, identical fingerprints and overlapping non-empty scaffolds.

Each episode samples up to 1,600 recorded active pairs without replacement, weighted by positive count to the power −.25. The first of each 32 candidates is active. The remaining alternatives exclude all known actives in that episode. These alternatives have unknown activity. Sample up to 1,800 same-ligand, document and endpoint comparisons with a measured active followed by a measured weak, downweighting papers in proportion to the inverse square root of their comparison counts. Standardise on ranking examples with a standard deviation floor .01.

```python
from aigis.phase17.protein.assay_objective import ConditionalStudy, standardise

head = ConditionalStudy(names, "full")
features, offset = standardise(raw, frozen_mean, frozen_sd)
loss = head.objective(features, offset, rank_rows=52 * 32)
```

A minibatch has 52 ranking groups followed by 220 measured pairs. The loss combines the 32-way categorical term and a pairwise logistic term, with a .005 mean squared score penalty. Use 260 AdamW updates with weight decay .18, one-cycle peak learning rate .008, warmup fraction .16 and gradient norm cap 3. Alternate through five training episodes. Average predictions across two seeds. Set the heads to eval mode for prediction.

To assess the response direction, fit the same data with full, moments and shuffled input modes. Moments includes exposure, average activity and the aligned static scores. Full adds local response directions. Shuffled substitutes their matched null. The residual contribution is the full score minus the moments score. The directly comparable control is shuffled minus moments. Add .65 times a residual to the existing unlinked score before reordering the same target slots. This is an experimental correction to ranking. It does not estimate a probability of binding.

## Apply the calibrated increment to an unseen protein

The **learned** input here is the score already produced by the functional alignment plus signed neural residual, before sorting the unlinked candidates. Keep the receiver and donor row orders fixed throughout. For each unlinked recipient, prepare its unscaled observation and response field heads, its .55-scaled aligned observation and .75-scaled response heads, and its .7-scaled prior. The last input is the positive donor distribution from strongest. The same trained response functions work for new proteins once these representations and a reference distribution are available.

The model records are lists under "full" and "moments". Each fitted head uses the fields mode, names, weights, mean and sd. Supply the same feature order and scaling for the two conditions. The optional "shuffled" comparison requires separately trained heads and its own calibration moments. No query-specific outcome or recipient history enters this API.

```python
from aigis.phase17.protein.assay_increment import (
    AssayCorrection, ReceiverHeads, ReferenceMoments,
)

heads = ReceiverHeads(observation_field, response_field, aligned_observation,
                      aligned_response, receptor_offset, donor_probability)
effect = AssayCorrection(fitted_records)

# Each batch consists of the graph/text, observation and response vectors
# of historical training ligands in the fixed reference panel.
reference = ReferenceMoments.estimate(
    effect.difference(heads.features(bank, *batch)) for batch in reference_batches
)

new_scores = effect.predict(learned, reference, bank, heads,
                            graph_text_query, observation_query, response_query)
```

Use 2,048 distinct ligands drawn once from the training fold. Store the reference IDs or their immutable feature matrices, the trained coefficient records, the donor assay bank, and the per-recipient mean and population SD. For new recipients the same reference ligands supply their calibration without any new activity labels. ReferenceMoments.estimate accepts streamed batches.

The calibrated score adds .60 times the clipped z-score of the full-minus-moments difference. The population variance has a .00025 floor and the z-score is clipped to ±3. The method="centred" variant adds .80 times the raw difference after subtracting its reference mean. These two variants replace the uncalibrated .65 increment. Reorder unlinked proteins within the original available unlinked positions only. Use batches small enough to hold the query-by-study and query-by-receiver arrays and reuse the training bank across batches.

## Compile an individual external receptor

The convenience adapter uses the shared donor heads, signed transfer parameters and reference normalisation of a fitted ranking model. Create an external receptor block with one row of ESM features and donor similarities. Provide the full set of annotation views in functional_alignment.VIEWS, using zero overlaps for missing annotations. The receptor must be unlinked to the measured donor families.

```python
from aigis.phase17.protein.assay_receivers import from_external, reference_ids

recipient = from_external(ranking, block, annotation_views, **resource)
index = reference_ids(training_ligand_ids)
reference = recipient.calibrate(bank, effect, batches(index))
base = next(ranking.score_blocks(query, [block]))["corrected"]
result = recipient.predict(base, bank, effect, reference,
                           query_graph_text, query_observation, query_response)
rank_score = result["adjusted"]
```

Use one common donor order. The ranking object is ExternalRanking. Its feature views used for nearest-neighbour retrieval may be half precision. Supply full precision projections to the assay model. The graph/text vector is the training-standardised dose_code without the constant bias coordinate. The other two vectors come from the query encoder.

- resource["centroids"], resource["measured"] and resource["active"] are donor ligand prototypes and observation counts. Use the fitted historical split.
- resource["link"], resource["prior"], resource["intercept"] and resource["scale"] are the link regression, support regression, scalar support intercept and frozen ReferenceScale.
- resource["signed"] contains one dictionary per fitted signed model. Include the CrossField state dictionary under state, the metadata normalisation vectors under mean and scale, and the frozen molecular norm ratio under head_ratio.
- batches(index) provides historical graph/text, observation and response matrices for the indicated training indices. Use the same 2,048 reference ligands for each new receptor. Cache the resulting scalars alongside the compiled receptor coefficients. Only the final three calls are needed for a new query on an already calibrated receptor.

The adapter does not infer target identity, annotations or affinities. It takes the same inputs for externally supplied receptors and for unlinked receptors already in a fixed catalogue. The model assigns a score even to a single receptor. Comparing that score with measured and related targets requires the mixed-catalogue allocation rule.
