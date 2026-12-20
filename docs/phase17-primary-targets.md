# A distribution over active and weak targets

A query has 48 contenders after the initial Broad and General predictions and the multiview additions. A small neural model assigns a probability to each contender as the primary active target and to the possibility of no active target. Training sums over every possible primary that agrees with the observed set, so the training data need no primary label.

Each possible primary gives two logits for every other contender. The first represents an assay record and the second represents activity given that record. A weak result informs both. An unobserved response has no conditional label. The null case permits only measured weak or unrecorded outcomes. All probabilities refer to the included candidates.

## Fit and use

Use the same panel, sources, cache, archive and outer holdout as the competition model. Give this trainer a new output directory. Use the GPU environment with PyTorch.

```sh
python -m research.phase17.primary --assets "$ASSETS" --panel "$PANEL" \
  --sources "$SOURCES" --packed "$PACKED" --cache "$CACHE" \
  --dest "$FITS" --holdout "$FOLD" --descriptors "$DESCRIPTORS" \
  --variants base_5221 implicit_5221 split_5221 pharm_7021
```

The base fit uses a shared query summary. The implicit fit adds learned interactions between candidates. The split model also uses global, domain and binding-site sequence vectors, study and panel overlap, and three relative response measures. Its conditional response branch excludes the two direct overlap features. The pharm variant increases the emphasis on measured activity. Graph rows follow the training catalogue. Keep the exact descriptor archive with each run.

For a new ligand, load the fitted competition scorer on the same holdout. The following route uses one primary model to reduce admission of measured weak candidates.

```python
from aigis.phase17.primary import Primary

primary = Primary.load(fits / "base_5221.pt", expected_fold=fold, device="cpu")
challenge.with_primary([primary], objective="response")
predictor.with_memory(panel, packed, competition=challenge)
predictor.with_witness(witness_dir)
predictor.with_local(local_dir, solo_policy, fold=fold, policy="both")
ranked = predictor.predict(smiles)
```

The response rule uses a log score combining active probability, the expected share of active labels and activity conditional on a record. It assigns 36% of the final challenge adjustment to these estimates after matching the local scale. Its replacement cost is 0.19. The alternative credit rule uses expected share and cost 0.46. A challenge protects the first four positions and allows up to three changes below them. For the graph variants, supply `graph=protein_graphs(descriptors, study_records(assets))` from the same module.

The separate expected-AP solver in `aigis.phase17.expected` integrates first and pairwise credits under the model. The tests enumerate all signed label sets in small examples. The research scoring path above uses the challenge rule. The solver is an experimental analysis option.
