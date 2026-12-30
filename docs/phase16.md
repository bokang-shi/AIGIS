# Joint Prediction

Both modes use the same six-stage AIGIS architecture, including the broad association predictor, the measured-endpoint predictor and multiview molecular attention. See [Architecture v1.0](architecture.md) for the shared stages. The fitted configurations below have their own candidate budgets and ranking rules.

**Independent Prediction** scores each molecule independently using stored chemical and biological evidence. Use `predict_many` for unrelated queries or evaluations that require one molecule at a time.

**Joint Prediction** also shares evidence between related, unlabelled query molecules. Use `predict_series` for a set of analogues from one synthesis programme, for example. Changing the set can change a result.

## Running the model

Prepare the GPU and nomination environments and shared reference resources using the [historical setup instructions](https://github.com/bokang-shi/AIGIS/blob/v1.0.0/docs/legacy.md#run-the-research-model). Use the same GPU environment and a separate private directory for the fitted series models. Set `AIGIS_SERIES_HEADS` to that directory. The directory must contain `heads.json`, `graphs.npz`, seven receiver files and five edge models. The loader checks the SHA-256 digests in the manifest. The trained models and licensed data are held separately.

Build the extra native kernel once in a fresh directory.

```bash
export AIGIS_SERIES_NATIVE="$WORK/native-series"
python -m aigis.phase16.compile "$AIGIS_SERIES_NATIVE"
```

```python
import os
from aigis.phase16 import SeriesPredictor

p = SeriesPredictor(
    os.environ["AIGIS_ROOT"],
    native=os.environ["AIGIS_NATIVE"],
    nomination_python=os.environ["AIGIS_NOMINATION_PYTHON"],
    series_native=os.environ["AIGIS_SERIES_NATIVE"],
    heads=os.environ["AIGIS_SERIES_HEADS"],
)
queries = ["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O"]
one = p.predict(queries[0])
independent = list(p.predict_many(queries))
joint = list(p.predict_series(queries))
for row in one["targets"]:
    print(row["rank"], row["gene"], row["uniprot"])
```

## How targets enter the list

1. The model first computes the molecular and reference evidence for each SMILES. It nominates 32 distinct candidates in the shared human catalogue.
2. Seven local models assess the evidence for each candidate. The independent policy combines those features with the original scores.
3. In Joint Prediction, the model finds up to 48 neighbours by centred cosine similarity in the learned molecular representation. It excludes self matches and identical first fingerprints. Five pair models estimate shared study or series membership, measurement, activity, conditional agreement and risk of transferring weak evidence. They see predicted scores and molecular features. They do not receive the supplied molecules' experimental outcomes. Neighbours can nominate up to 24 additional targets. Queries without an eligible neighbour fall back to the individual policy.
4. Separate linear combinations of 32 features score admission and ordering. The highest ten admission scores determine membership. The priority score establishes an initial order. Quantitative dose evidence can change their order. Both scores are ranking values. They do not represent probabilities or measured affinities.

The series spans the entire input to one call. `batch_size` controls encoding memory. It does not define the scientific series. Neighbour search compares all pairs in blocks.

## Optional historical and multi-step evidence

Use `HistorySeriesPredictor` when the labelled reference library is available and eligible. It applies the earlier local measured-evidence rule (`specific_witness`) to each molecule. Up to 14 additional targets come from the reference library. An explicit series can add another 24 targets, for at most 70 nominees. Independent Prediction uses the original historical rule, including its dose ordering.

```python
from aigis.phase16 import HistorySeriesPredictor, Transfer

p = HistorySeriesPredictor(
    os.environ["AIGIS_ROOT"],
    native=os.environ["AIGIS_NATIVE"],
    nomination_python=os.environ["AIGIS_NOMINATION_PYTHON"],
    series_native=os.environ["AIGIS_SERIES_NATIVE"],
    heads=os.environ["AIGIS_SERIES_HEADS"],
    witness_dir=os.environ["AIGIS_WITNESS"],
    history_policy=os.environ["AIGIS_HISTORY_POLICY"],
    transfer=Transfer(horizon=48, response=3.0),
)
```

`AIGIS_WITNESS` points to the private directory containing the fitted local measured-evidence model. The separate policy JSON needs `version` 1, `anchor` set to `specific_witness`, `coeff` as the two rows of 32 fitted history-series coefficients and `dose` as a nonnegative number. A training library must exclude the held molecules, study groups and date ranges required by the comparison.

The optional `transfer` argument works with either predictor. Leave it out for direct-neighbour scoring. When supplied, it changes only `predict_series`. It propagates predictions through a sparse graph of related molecules. Edge strengths use molecular similarity, predicted common series membership and overlap of the local neighbourhoods. Repeated multiplication removes paths ending at the starting fingerprint and retains up to 160 destinations per row. The algorithm reads fixed donor predictions throughout. A second term uses the difference between predicted active and weak evidence divided by their sum plus a positive smoothing constant. Set `response=0` to remove this term. Setting `confidence="dense"` reduces the contribution from poorly supported neighbourhoods. The horizon counts graph steps, not targets, compounds or training epochs.

## Fitting the additional heads

Use `aigis.phase16.training.fit_receivers` and `fit_edges` with cross-fitted backbone predictions on the historical training rows. The receivers use the 32 candidates per row and historical protein support counts. Provide separate disjoint sparse positive and weak matrices aligned to the 2,637-column human index. Unmeasured pairs have neither entry. The edge fit additionally takes packed fingerprints (five rows of 256 bytes per compound), grouping labels, a complete 48-neighbour training graph and the compiled `SeriesKernel`. Form graphs wholly within the eligible partitions. The component label supplies training supervision only. Never build a training graph through evaluation compounds.

The two policy matrices each have shape 2 × 32. Select these and the dose weights on development folds, then call `aigis.phase16.heads.write_heads` to assemble the frozen private directory. Keep each fit in a new directory. A subsequent refit on a larger reference bank is a different model.

The mixed-catalogue, joint cold-start and measured-response modules implement separate research comparisons. Calling `SeriesPredictor` does not run these auxiliary experiments. See [legacy documentation](legacy.md) for earlier resource paths.

## Choosing how much information to share

`AdaptiveSeriesPredictor` chooses a route for each submitted molecule. It needs the same resources as `HistorySeriesPredictor`, a second policy file and a directory containing `selection.json` and the associated comparison models. Set the environment variables below to the relevant private files or directories.

```python
import os
from aigis.phase16 import AdaptiveSeriesPredictor

model = AdaptiveSeriesPredictor(
    os.environ["AIGIS_ROOT"],
    native=os.environ["AIGIS_NATIVE"],
    nomination_python=os.environ["AIGIS_NOMINATION_PYTHON"],
    series_native=os.environ["AIGIS_SERIES_NATIVE"],
    heads=os.environ["AIGIS_SERIES_HEADS"],
    history_policy=os.environ["AIGIS_HISTORY_POLICY"],
    protection_policy=os.environ["AIGIS_PROTECTION_POLICY"],
    selector=os.environ["AIGIS_SELECTOR"],
    witness_dir=os.environ["AIGIS_WITNESS"],
)
for result in model.predict_series(queries):
    print(result["route"], result["centred"], result["targets"][0]["gene"])
```

The four alternatives use the individual ranking, one-step evidence transfer, indirect transfer with confidence estimated for each target, or a more selective transfer policy. The same molecule can take a different route in a different series. Independent Prediction keeps the individual ranking.

For each pair of alternatives, a classifier estimates which ranking is more useful. Its inputs describe molecular similarity, agreement between proposed rankings and the neighbourhood's predicted target profiles. The default decision combines the worst predicted pairwise margin with 0.15 times their sum. This discourages routes that are likely to lose badly against any one alternative.

For the last two routes the model then adjusts the scores using the difference between transferred evidence and a chemically weighted neighbourhood. This reduces the reward for a target that already ranks highly among chemically similar molecules. Pass `centred=False` to omit this step. The decision itself always uses the four original proposals. The final dose step reorders only the ten selected proteins.

To fit this selector, calculate the four predictions on held groups within training data. Compare changes in utility on the same molecules and keep all presentations of a group together. Use `profiles.comparison_inputs`, `selection.fit_comparison` and `selection.write_selector` to build a separate selector directory. Record which utility, grouping and seeds produced each fit.

For strict CUDA replay set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python and call `torch.use_deterministic_algorithms(True)` before creating the predictor. Keep the GPU, library versions and encoding batch size fixed. Small floating-point changes can affect nearly tied predictions.

## Learning how reported targets occur together

The mixed-catalogue predictor can rank sets of targets as well as individual
proteins. Train `profile_sets.ProfileMixture` on candidate sets from held-out
training groups. It predicts several possible target profiles for a molecule
and estimates the probability of each. `profile_predictor.rank_profiles`
combines these predictions with an earlier committee. Keep the candidate
order identical for every array in `Slate` and `Pair`.

For a fixed set of ten, `profile_ranking.moments` calculates contributions to
expected average precision from individual targets and pairs. Use
`optimal_order` to find a permutation, or `profile_utility.decisions` to
trade off expected precision and average precision. Set membership here
means a recorded association. The number of records can depend on how
extensively a compound was studied.

`profile_direct.direct` accepts a profile odds ratio of one for ordinary
single-molecule use. The optional `profile_cohort.leave_one_out` uses
unlabelled neighbours to estimate how often broad profiles occur in the
query collection. Report this option separately as it depends on the batch.

## Response and transfer

`local_response.contrastive_response` compares a pair of measured-response
predictions with historical ligand evidence. Keep the first-minus-second
target convention for every margin. `response_visibility` and
`conditional_null` separate expected measurement from evidence of activity.
Use `adaptive_bridge.train_bridge` to fit a transfer rule on held-out training
predictions. The optional PyTorch `donor_attention` module weights individual
donors. Fit these models on training records only and retain the same
molecule and protein exclusions when constructing their features.

These modules are separate research components. Using Joint Prediction as shown
above does not automatically enable them. The tests under
`tests/test_phase16_*.py` contain small synthetic examples.

### Target sets and biological transfer

Fit `profile_kernel.GlobalKernel.learn` once per permitted reference split.
It takes a sparse binary ligand-by-protein matrix and batches of row indices
and packed fingerprint bytes. The two global searches use a centred cosine
score and a bit frequency ratio. `extend` keeps the local nominations and
adds candidates from both searches. Apply the final prediction budget after
reranking this union.

The size-conditioned model learns how to distribute probability over
unordered target sets. `profile_size_fit` learns the relative target scores.
`profile_distribution` models how many records a molecule may have.
`profile_size_order.moments` combines the two. The actual number of records
for a query is never an inference input. For an extra evidence channel,
`profile_reweight.fit` learns the adjustment on held training predictions.
Its joint setting updates the probabilities of the latent states as well as
the targets within each state.

For related proteins, `exchange.Exchange` pairs reference compounds with
opposite preferences. The optional PyTorch `contrast_reader.Reader` learns
how strongly to weight their differences. `programme_model.ProgrammeModel`
separates the probability that a target was measured from the response
conditional on measurement. Its reference protein axis must stay in the
same order during fitting and prediction.

## Molecular response and independent donor evidence

The optional PyTorch models accept packed binary fingerprints (five sets of
2,048 bits, least significant bit first within each byte), the corresponding
2,048-dimensional graph embedding and a Boolean vector marking valid graph
embeddings. Each returns a tensor of shape [molecules, 6, targets]. The first
three heads estimate recorded activity, observation and conditional response.
The other three provide source and endpoint adjustments. A checkpoint must
retain the fitted graph mean and the exact training target order.

- `chemical_states.ChemicalStates` learns a latent distribution for each
  compound and target. Its multisite readout averages conditional response
  probabilities with learned measurement weights. These states have no
  assigned physical binding poses. Setting `contexts=0` gives the direct head.
- `protein_routes.Facet` uses the direct head and a matrix with one descriptor
  row per receptor. It chooses the balance of fingerprint and graph evidence
  independently for each of the three main heads at every compound and target.
  Pass `explain=True` to inspect the mixing weights and residual logits.
  Setting `bio=0` retains learned receptor keys and drops the descriptor
  contribution. Missing graph embeddings contribute zero to the graph route.

For reference-based scoring, `profile_neighbourhood.Regimes` derives expert
weights from donor similarities. The training conditions can hide donors
from the same publication or restrict the nearest available analogue.
Prediction uses the same ordinary search for every expert.
`profile_relay.Relay` transfers evidence through protein links while excluding
a compound from the indirect path if it directly measured the candidate.
`switch_transfer` provides PyTorch modules for pairwise response contrasts.
These components are separate research alternatives. They do not change
the default predictor or require any private predictors for their tests.

## Interpreting donors and assay coverage

Use the following functions with source and target orders fixed at fitting time.
All controls act on historical reference information or the fitted scores. Keep
both molecular and receptor groups disjoint in joint cold-start comparisons.

- `ligand_exposure` transfers the distribution of ligands measured on each
  receptor. A positive difference may reflect assay selection. Use
  `aligned_transfer` to compare receptor-aligned profiles to the same
  profiles with the protein identities shuffled.
- `signed_response` evaluates how reallocating donor weight would change a
  prediction. Compute training features in held groups with the corresponding
  pairs removed, then fit the calibration on those features. At inference,
  supply cross-similarities to the reference and the fitted calibration.
- `profile_rewire` swaps destinations in a directed graph within user-supplied
  groups. It preserves source weights and node degrees. Report the fraction
  of edges that actually changed when using narrow groups.
- `profile_knockout` apportions changes from two biological input channels
  using four passes through the same frozen estimator. `profile_carry` applies
  a score correction only to eligible candidates. These operations measure
  model dependence on an input. They cannot establish a physical interaction.

## Measuring transfer under evidence exclusions

`masked_profiles.ProfileCounts` keeps a count of the bits present in the
active ligands of each target. Start from a reference excluding the training
pseudoqueries. For a query with a withheld study, pass the same excluded rows
to the local search and to `ProfileCounts.masked`. Replace the affected
cosines, log likelihood ratios and support counts before nominating targets.
Exclude zero-support columns from both calibration and selection. The global
unlabelled bit metric is fixed within each training split.

`class_transfer.pool` shrinks the relative exposure scores of a fixed receptor
catalogue towards the mean score of each family. The count rule retains a
fraction 2/(m+1) of the deviation from the mean for a family of m proteins.
Each query is independent. The positive slope leaves the order of proteins
within a family unchanged.

## Molecular attention

`molecular_views.ViewModel` is a separate molecular estimator. It accepts
five packed fingerprint arrays per molecule, a 2,048-element graph embedding,
a 768-element chemical language embedding and a Boolean availability vector
for each embedding. Use finite placeholders and false masks for missing views.
Six attention pools operate on a whole-fingerprint token, five fingerprint
tokens and the two molecular embedding tokens. The six result heads use
the same target axis and ordering as `phase15.molecular.models.activate`.
Attention weights describe the model's weighting, not a causal effect.

```python
import torch
from aigis.phase16.molecular_views import ViewModel

model = ViewModel(checkpoint["config"], len(targets))
model.load_state_dict(checkpoint["state"], strict=True)
model.eval()
with torch.inference_mode():
    logits, _, attention, latent = model(
        packed, graph, graph_ok, language, language_ok, details=True
    )
```

Supply the fitted checkpoint, ordered catalogue and features from the same
run. The graph mean, language mean and language scale are model buffers.
The shared architecture includes multiview attention. Running this example alone
does not change the fitted models used for Joint Prediction. A change to a molecular
channel requires the corresponding downstream fits.
